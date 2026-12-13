#!/usr/bin/env python3
"""Clean full CelebA producer derived from the immutable Face notebooks."""
from __future__ import annotations

import argparse, copy, hashlib, json, math, random, sys
from datetime import datetime, timezone
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.ao.quantization import disable_observer, get_default_qat_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from face_model_kit import EMBED_DIM, IMG_H, IMG_W, Encoder  # noqa: E402

EXPECTED_IMAGES, EXPECTED_IDENTITIES = 202_599, 10_177
EXPECTED_SPLIT, EXPECTED_TRAIN_IMAGES = (8_141, 1_017, 1_019), 161_914


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def locate_dataset(root):
    for base in (root, root / "celeba", root / "CelebA"):
        found = base / "img_align_celeba", base / "identity_CelebA.txt", base / "list_eval_partition.txt"
        if found[0].is_dir() and found[1].is_file() and found[2].is_file(): return found
    raise RuntimeError(f"CelebA not found below {root}; expected img_align_celeba/ and both metadata files")


def read_population(identity_file, image_dir):
    by_identity, missing = {}, []
    with identity_file.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if len(fields) != 2: raise RuntimeError(f"malformed identity line {line_number}")
            filename, identity = fields; path = image_dir / filename
            if not path.is_file() and len(missing) < 10: missing.append(filename)
            by_identity.setdefault(int(identity), []).append(path)
    count = sum(map(len, by_identity.values()))
    if (count, len(by_identity)) != (EXPECTED_IMAGES, EXPECTED_IDENTITIES):
        raise RuntimeError(f"population mismatch: {count} images/{len(by_identity)} identities")
    if missing: raise RuntimeError(f"aligned images missing (first {len(missing)}): {missing}")
    return by_identity


def identity_split(by_identity, seed):
    identities = list(by_identity); random.Random(seed).shuffle(identities)
    n_train, n_val = int(len(identities) * .8), int(len(identities) * .1)
    split = identities[:n_train], identities[n_train:n_train+n_val], identities[n_train+n_val:]
    if tuple(map(len, split)) != EXPECTED_SPLIT: raise RuntimeError("identity split contract failed")
    if sum(len(by_identity[i]) for i in split[0]) != EXPECTED_TRAIN_IMAGES:
        raise RuntimeError("training-image split contract failed; seed/order changed")
    return split


class IdentityDataset(Dataset):
    def __init__(self, by_identity, identities, transform):
        self.transform = transform; self.identity_list = sorted(identities)
        dense = {identity: index for index, identity in enumerate(self.identity_list)}
        self.samples = [(path, dense[identity]) for identity in identities for path in by_identity[identity]]
    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image: return self.transform(image.convert("RGB")), label


class PairDataset(Dataset):
    def __init__(self, by_identity, identities, n_pairs, transform, seed):
        self.transform = transform; rng = random.Random(seed); identities = list(identities); self.pairs = []
        for index in range(n_pairs):
            if index % 2 == 0:
                identity = rng.choice(identities)
                if len(by_identity[identity]) < 2: continue
                a, b = rng.sample(by_identity[identity], 2); self.pairs.append((a,b,1,identity,identity))
            else:
                aid, bid = rng.sample(identities, 2)
                self.pairs.append((rng.choice(by_identity[aid]), rng.choice(by_identity[bid]),0,aid,bid))
    def __len__(self): return len(self.pairs)
    def __getitem__(self, index):
        a,b,label,aid,bid = self.pairs[index]
        with Image.open(a) as ia, Image.open(b) as ib:
            return self.transform(ia.convert("RGB")), self.transform(ib.convert("RGB")), torch.tensor(float(label)), aid, bid


class ArcMarginProduct(nn.Module):
    def __init__(self, embed_dim, num_classes, scale=30., margin=.30):
        super().__init__(); self.scale=scale; self.weight=nn.Parameter(torch.randn(num_classes,embed_dim)*.01)
        self.cos_m,self.sin_m=math.cos(margin),math.sin(margin); self.threshold=math.cos(math.pi-margin); self.mm=math.sin(math.pi-margin)*margin
    def forward(self, embeddings, labels):
        cosine=embeddings@F.normalize(self.weight,p=2,dim=1).t(); sine=torch.sqrt((1.-cosine.square()).clamp(min=1e-9))
        phi=torch.where(cosine>self.threshold,cosine*self.cos_m-sine*self.sin_m,cosine-self.mm)
        one_hot=torch.zeros_like(cosine).scatter_(1,labels.view(-1,1),1.); return (one_hot*phi+(1.-one_hot)*cosine)*self.scale


@torch.no_grad()
def pair_distances(encoder, loader, device):
    encoder.eval(); distances=[]; labels=[]
    for a,b,target,_aid,_bid in loader:
        distances.append(torch.norm(encoder(a.to(device))-encoder(b.to(device)),dim=1).cpu()); labels.append(target)
    return torch.cat(distances), torch.cat(labels)


def best_threshold(distances, labels):
    best_accuracy,best_value=0.,0.
    for threshold in torch.arange(0.,distances.max().item()+.05,.05):
        accuracy=((distances<threshold).float()==labels).float().mean().item()
        if accuracy>best_accuracy: best_accuracy,best_value=accuracy,threshold.item()
    return best_value,best_accuracy


def train_arcface(phase, encoder, head, train_loader, val_loader, device, output, epochs):
    criterion=nn.CrossEntropyLoss(); optimizer=torch.optim.Adam(list(encoder.parameters())+list(head.parameters()),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,"max",factor=.5,patience=2); best=0.; history=[]
    for epoch in range(1,epochs+1):
        encoder.train(); head.train(); loss_sum=correct=seen=0
        for images,labels in tqdm(train_loader,desc=f"{phase} {epoch}/{epochs}"):
            images,labels=images.to(device),labels.to(device); optimizer.zero_grad(); logits=head(encoder(images),labels)
            loss=criterion(logits,labels); loss.backward(); optimizer.step(); loss_sum+=loss.item()*len(labels); seen+=len(labels); correct+=int((logits.argmax(1)==labels).sum())
        distances,targets=pair_distances(encoder,val_loader,device); threshold,accuracy=best_threshold(distances,targets); scheduler.step(accuracy)
        row={"phase":phase,"epoch":epoch,"loss":loss_sum/seen,"train_accuracy":correct/seen,"validation_accuracy":accuracy,"threshold":threshold}
        history.append(row); print(f"[EPOCH] {row}",flush=True)
        if accuracy>best: best=accuracy; torch.save(encoder.state_dict(),output/f"siamese_celeba_arcface_{phase}_best.pth")
        torch.save({"epoch":epoch,"encoder_state_dict":encoder.state_dict(),"arcface_state_dict":head.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":scheduler.state_dict(),"best_val_acc":best},output/f"arcface_{phase}_epoch{epoch}.pth")
    return history


def train_qat(train_dataset, val_loader, output, device, identities, epochs, workers):
    encoder=Encoder(); encoder.load_state_dict(torch.load(output/"siamese_celeba_arcface_aug_best.pth",map_location="cpu"))
    head=ArcMarginProduct(EMBED_DIM,identities); head.load_state_dict(torch.load(output/"arcface_aug_epoch25.pth",map_location="cpu")["arcface_state_dict"])
    prepared=prepare_qat_fx(encoder.train(),get_default_qat_qconfig_mapping("fbgemm").set_module_name("embedding",None),(torch.randn(1,3,IMG_H,IMG_W),)).to(device); head=head.to(device)
    loader=DataLoader(train_dataset,batch_size=16,shuffle=True,num_workers=workers); optimizer=torch.optim.Adam(list(prepared.parameters())+list(head.parameters()),lr=1e-5,weight_decay=1e-4)
    criterion=nn.CrossEntropyLoss(); best=0.; history=[]
    for epoch in range(1,epochs+1):
        prepared.train(); head.train()
        if epoch-1>=3: prepared.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
        if epoch-1>=epochs-2: prepared.apply(disable_observer)
        loss_sum=correct=seen=0
        for images,labels in tqdm(loader,desc=f"QAT {epoch}/{epochs}"):
            images,labels=images.to(device),labels.to(device); optimizer.zero_grad(); logits=head(prepared(images),labels); loss=criterion(logits,labels); loss.backward(); optimizer.step()
            loss_sum+=loss.item()*len(labels); seen+=len(labels); correct+=int((logits.argmax(1)==labels).sum())
        fake_d,targets=pair_distances(prepared,val_loader,device); fake_t,fake_acc=best_threshold(fake_d,targets)
        candidate=convert_fx(copy.deepcopy(prepared).cpu().eval()); int8_d,int8_targets=pair_distances(candidate,val_loader,torch.device("cpu")); int8_t,int8_acc=best_threshold(int8_d,int8_targets)
        row={"phase":"qat","epoch":epoch,"loss":loss_sum/seen,"train_accuracy":correct/seen,"fake_quant_accuracy":fake_acc,"fake_quant_threshold":fake_t,"int8_accuracy":int8_acc,"int8_threshold":int8_t}; history.append(row); print(f"[EPOCH] {row}",flush=True)
        if int8_acc>best:
            best=int8_acc; torch.save({"epoch":epoch,"prepared_state_dict":prepared.state_dict(),"fake_quant_val_acc":fake_acc,"int8_val_acc":int8_acc,"int8_threshold":int8_t,"backend":"fbgemm","image_size":(IMG_H,IMG_W),"observers_frozen":epoch>=epochs-1,"bn_frozen":epoch>=4},output/"siamese_celeba_qat_best.pth")
    torch.save({"epoch":epochs,"prepared_state_dict":prepared.state_dict(),"backend":"fbgemm","image_size":(IMG_H,IMG_W)},output/"siamese_celeba_qat_last.pth")
    torch.save({"qat_encoder_state_dict":prepared.state_dict(),"arcface_state_dict":head.state_dict(),"best_qat_int8_val_acc":best},output/"siamese_celeba_qat_full.pth"); return history


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--data-dir",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--base-epochs",type=int,default=15); parser.add_argument("--aug-epochs",type=int,default=25); parser.add_argument("--qat-epochs",type=int,default=5); parser.add_argument("--batch",type=int,default=64); parser.add_argument("--workers",type=int,default=2); parser.add_argument("--seed",type=int,default=777); parser.add_argument("--prepare-only",action="store_true"); parser.add_argument("--stop-after",choices=["base"]); args=parser.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); image_dir,identity_file,partition_file=locate_dataset(args.data_dir.resolve()); by_identity=read_population(identity_file,image_dir); train_ids,val_ids,test_ids=identity_split(by_identity,args.seed)
    summary={"images":EXPECTED_IMAGES,"identities":EXPECTED_IDENTITIES,"train_identities":len(train_ids),"validation_identities":len(val_ids),"test_identities":len(test_ids),"train_images":EXPECTED_TRAIN_IMAGES,"identity_file_sha256":sha256(identity_file),"partition_file_sha256":sha256(partition_file)}; print(f"[DATASET] {summary}",flush=True)
    output=args.output_dir.resolve(); output.mkdir(parents=True,exist_ok=False); (output/"dataset_audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if args.prepare_only:return 0
    train_t=transforms.Compose([transforms.Resize((IMG_H,IMG_W),interpolation=transforms.InterpolationMode.NEAREST),transforms.RandomHorizontalFlip(.5),transforms.ColorJitter(brightness=.3,contrast=.3,saturation=.2,hue=.05),transforms.ToTensor(),transforms.RandomErasing(p=.25,scale=(.02,.08))]); eval_t=transforms.Compose([transforms.Resize((IMG_H,IMG_W),interpolation=transforms.InterpolationMode.NEAREST),transforms.ToTensor()])
    train_ds=IdentityDataset(by_identity,train_ids,train_t); train_loader=DataLoader(train_ds,batch_size=args.batch,shuffle=True,num_workers=args.workers,pin_memory=True); val_loader=DataLoader(PairDataset(by_identity,val_ids,2000,eval_t,args.seed+1),batch_size=16,shuffle=False,num_workers=args.workers)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); encoder=Encoder().to(device); head=ArcMarginProduct(EMBED_DIM,len(train_ids)).to(device); history=train_arcface("base",encoder,head,train_loader,val_loader,device,output,args.base_epochs)
    if args.stop_after == "base":
        config={key:(str(value) if isinstance(value,Path) else value) for key,value in vars(args).items()}; report={"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),"source":"adapted from immutable FirstModelTraining.ipynb cells 1-14 and 25","status":"validation_run_complete","stopped_after":"base","config":config,"dataset":summary,"history":history}; (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); print(f"[DONE] base training + validation completed; stopped before augmentation/QAT: {output}"); return 0
    aug_encoder=Encoder().to(device); aug_encoder.load_state_dict(torch.load(output/"siamese_celeba_arcface_base_best.pth",map_location=device)); aug_head=ArcMarginProduct(EMBED_DIM,len(train_ids)).to(device); history+=train_arcface("aug",aug_encoder,aug_head,train_loader,val_loader,device,output,args.aug_epochs)
    if args.aug_epochs!=25: raise RuntimeError("QAT continuation requires the notebook's 25 augmented epochs")
    history+=train_qat(train_ds,val_loader,output,device,len(train_ids),args.qat_epochs,args.workers)
    config={key:(str(value) if isinstance(value,Path) else value) for key,value in vars(args).items()}; report={"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),"source":"adapted from immutable FirstModelTraining.ipynb cells 1-14,25,23,33-34","config":config,"dataset":summary,"history":history}; (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); print(f"[DONE] {output}"); return 0


if __name__=="__main__": raise SystemExit(main())
