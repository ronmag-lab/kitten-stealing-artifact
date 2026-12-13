"""Evaluate the fixed seven-bit SVG encoder through Canvas rasterization."""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"models/wordsearch"))
sys.path.insert(0,str(Path(__file__).resolve().parent))

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"compiler"))
from wordsearch_graph import extract_filters, extract_filter, balanced_reduce, unsplit_block, _terminal_dilate12, _terminal_flood, _word_detector, _bit_subgraph, _ink_line, full28_filter, _flood_lines, combined_stripes_filter

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.options import Options


HERE = Path(__file__).resolve().parents[3] / "models/wordsearch"
OUT = HERE / "artifacts" / "fixed_codebook127"
DATASET = HERE / "artifacts" / "canonical_600x800"
WIDTH, HEIGHT, GAP = 600, 800, 32


APP = r"""
const CFG=__CONFIG__;
window.__done=false;window.__fatal=null;window.__results=[];
window.__progress={done:0,total:CFG.pages.length,page:null,bit:null};
function load(src){return new Promise((resolve,reject)=>{const image=new Image();
  image.onload=()=>resolve(image);image.onerror=reject;image.src=src})}
function scan(data,canvasWidth,x0){
  let active=0,maxValue=0;
  for(let y=0;y<CFG.height;y++){
    let offset=(y*canvasWidth+x0)*4;
    for(let x=0;x<CFG.width;x++,offset+=4){
      const value=Math.max(data[offset],data[offset+1],data[offset+2]);
      if(value){active++;if(value>maxValue)maxValue=value;}
    }
  }
  return {received:active>0,active_pixels:active,max_value:maxValue};
}
async function classify(page){
  const image=await load(page.image);
  const canvas=document.createElement('canvas');
  canvas.width=CFG.filters.length*CFG.width+(CFG.filters.length-1)*CFG.gap;
  canvas.height=CFG.height;
  const ctx=canvas.getContext('2d');
  for(let bit=0;bit<CFG.filters.length;bit++){
    window.__progress.page=page.page_id;window.__progress.bit=bit;
    ctx.filter='url(#'+CFG.filters[bit]+')';
    ctx.drawImage(image,bit*(CFG.width+CFG.gap),0,CFG.width,CFG.height);
  }
  ctx.filter='none';
  const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data;
  const signals=CFG.filters.map((_,bit)=>scan(
    pixels,canvas.width,bit*(CFG.width+CFG.gap)));
  const bits=signals.map(signal=>signal.received?1:0);
  const code=bits.reduce((value,bit,index)=>value+(bit<<index),0);
  canvas.width=1;canvas.height=1;
  return {...page,bits_lsb_first:bits,code,signals,correct:code===page.expected_code};
}
async function run(){
  for(const page of CFG.pages){
    window.__results.push(await classify(page));window.__progress.done++;
    window.__progress.bit=null;
    await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
  }
  window.__done=true;
}
run().catch(error=>{window.__fatal=String(error&&error.stack?error.stack:error);
  window.__done=true;});
"""

BIT_APP = r"""
const CFG=__CONFIG__;
window.__done=false;window.__fatal=null;window.__results=[];
window.__progress={done:0,total:CFG.pages.length};
function load(src){return new Promise((resolve,reject)=>{const image=new Image();
  image.onload=()=>resolve(image);image.onerror=reject;image.src=src})}
function scan(data){
  let active=0,maxValue=0;
  for(let offset=0;offset<data.length;offset+=4){
    const value=Math.max(data[offset],data[offset+1],data[offset+2]);
    if(value){active++;if(value>maxValue)maxValue=value;}
  }
  return {received:active>0,active_pixels:active,max_value:maxValue};
}
async function run(){
  const canvas=document.createElement('canvas');canvas.width=CFG.width;canvas.height=CFG.height;
  const ctx=canvas.getContext('2d');
  for(const page of CFG.pages){
    const image=await load(page.image);ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.filter='url(#bank)';ctx.drawImage(image,0,0,CFG.width,CFG.height);ctx.filter='none';
    const signal=scan(ctx.getImageData(0,0,canvas.width,canvas.height).data);
    window.__results.push({page_id:page.page_id,...signal});window.__progress.done++;
    await new Promise(resolve=>requestAnimationFrame(()=>setTimeout(resolve,0)));
  }
  canvas.width=1;canvas.height=1;window.__done=true;
}
run().catch(error=>{window.__fatal=String(error&&error.stack?error.stack:error);
  window.__done=true;});
"""

DYNAMIC_APP = r"""
const CFG=__CONFIG__,defs=document.getElementById('dynamic-defs');
window.__done=false;window.__fatal=null;window.__results=[];
window.__progress={done:0,total:CFG.pages.length,page:null,bit:null};
const frame=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
function load(src){return new Promise((resolve,reject)=>{const image=new Image();
  image.onload=()=>resolve(image);image.onerror=reject;image.src=src})}
function scan(data){let active=0,maxValue=0;
  for(let offset=0;offset<data.length;offset+=4){
    const value=Math.max(data[offset],data[offset+1],data[offset+2]);
    if(value){active++;if(value>maxValue)maxValue=value;}}
  return {received:active>0,active_pixels:active,max_value:maxValue};}
async function run(){
  for(const page of CFG.pages){
    const image=await load(page.image),signals=[];
    for(let bit=0;bit<7;bit++){
      window.__progress.page=page.page_id;window.__progress.bit=bit;
      defs.innerHTML=CFG.filterXML[bit];await frame();
      const canvas=document.createElement('canvas');canvas.width=CFG.width;canvas.height=CFG.height;
      const ctx=canvas.getContext('2d');ctx.filter='url(#bank)';
      ctx.drawImage(image,0,0,CFG.width,CFG.height);ctx.filter='none';
      signals.push(scan(ctx.getImageData(0,0,canvas.width,canvas.height).data));
      canvas.width=1;canvas.height=1;canvas.remove();defs.replaceChildren();await frame();
    }
    const bits=signals.map(signal=>signal.received?1:0);
    const code=bits.reduce((value,bit,index)=>value+(bit<<index),0);
    window.__results.push({...page,bits_lsb_first:bits,code,signals,
      correct:code===page.expected_code});window.__progress.done++;
  }
  window.__progress.bit=null;window.__done=true;
}
run().catch(error=>{window.__fatal=String(error&&error.stack?error.stack:error);
  window.__done=true;});
"""














TERMINALS = {"dilate12": _terminal_dilate12, "flood": _terminal_flood}














def build_bit_runner(bit: int, pages: list[dict]) -> Path:
    config = {
        "pages": [{"page_id": page["page_id"],
                   "image": (DATASET / page["image"]).resolve().as_uri()}
                  for page in pages],
        "width": WIDTH, "height": HEIGHT,
    }
    runner = OUT / f"_canvas_bit_{bit}_runner.html"
    runner.write_text(
        '<!doctype html><meta charset="utf-8"><svg width="0" height="0"><defs>'
        + extract_filter(bit) + '</defs></svg><script>'
        + BIT_APP.replace("__CONFIG__", json.dumps(config)) + '</script>', encoding="utf-8")
    return runner


def build_dynamic_runner(pages: list[dict], kernel_mode: str) -> Path:
    if kernel_mode == "split7x9":
        filter_xml = [extract_filter(bit) for bit in range(7)]
    else:
        manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        specs = json.loads((OUT / "split7x9_kernels.json").read_text(encoding="utf-8"))
        threshold_data = json.loads((OUT / "per_word_thresholds.json").read_text(encoding="utf-8"))
        thresholds = {word: float(value) for word, value in threshold_data["thresholds"].items()}
        filter_xml = [full28_filter(words, specs, thresholds)
                      for words in manifest["bit_groups"]]
    config = {
        "pages": [{**page, "image": (DATASET / page["image"]).resolve().as_uri()}
                  for page in pages],
        "filterXML": filter_xml,
        "width": WIDTH, "height": HEIGHT,
    }
    first_page = pages[0]["page_id"] if pages else "empty"
    last_page = pages[-1]["page_id"] if pages else "empty"
    # A unique path avoids racing Chrome's delayed release of the previous
    # file-backed document when each accuracy batch uses a fresh process.
    runner = OUT / f"_canvas_dynamic_{kernel_mode}_{first_page}_{last_page}_runner.html"
    runner.write_text(
        '<!doctype html><meta charset="utf-8"><svg width="0" height="0">'
        '<defs id="dynamic-defs"></defs></svg><script>'
        + DYNAMIC_APP.replace("__CONFIG__", json.dumps(config)) + '</script>', encoding="utf-8")
    return runner


def build_runner(pages: list[dict]) -> Path:
    config = {
        "pages": [{**page, "image": (DATASET / page["image"]).resolve().as_uri()}
                  for page in pages],
        "filters": [f"bit_{bit}" for bit in range(7)],
        "width": WIDTH, "height": HEIGHT, "gap": GAP,
    }
    runner = OUT / "_canvas_accuracy_runner.html"
    runner.write_text(
        '<!doctype html><meta charset="utf-8"><svg width="0" height="0"><defs>'
        + extract_filters() + '</defs></svg><script>'
        + APP.replace("__CONFIG__", json.dumps(config)) + '</script>', encoding="utf-8")
    return runner


def driver(device_scale_factor: float | None = None) -> webdriver.Chrome:
    """Create the accuracy browser on the canonical 600x800 canvas grid.

    ``device_scale_factor`` changes only the browser/display DPR used by the
    portability gate.  The detector input and output remain 600x800 canvas
    backing pixels, which is the coordinate system in which the published
    kernels and thresholds were calibrated.
    """
    if device_scale_factor is not None and device_scale_factor <= 0:
        raise ValueError("device_scale_factor must be positive")
    options = Options()
    # Chrome 151 selects SwiftShader for new-headless mode on Linux.  The
    # deployed Word Search graph is intentionally GPU-sized and takes hours
    # under software rasterization.  Windows headless Chrome retains hardware
    # acceleration; Linux therefore uses the installed Chrome in a real
    # desktop session, as the cross-origin runners already do.
    if sys.platform == "win32":
        options.add_argument("--headless=new")
    options.add_argument("--allow-file-access-from-files")
    options.add_argument("--window-size=600,800")
    options.page_load_strategy = "none"
    browser = webdriver.Chrome(options=options)
    browser.set_script_timeout(600)
    browser.command_executor._client_config.timeout = 600
    if device_scale_factor is not None:
        browser.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": WIDTH, "height": HEIGHT,
            "deviceScaleFactor": float(device_scale_factor), "mobile": False})
    return browser


def run_pages(page_ids: list[int]) -> list[dict]:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if any(not 0 <= page_id < len(manifest["pages"]) for page_id in page_ids):
        raise ValueError(page_ids)
    runner = build_runner([manifest["pages"][page_id] for page_id in page_ids])
    browser = driver()
    try:
        browser.get(runner.resolve().as_uri())
        deadline = time.monotonic() + max(300, 300 * len(page_ids))
        last_progress = None
        while time.monotonic() < deadline:
            state = browser.execute_script(
                "return {done:window.__done,fatal:window.__fatal,"
                "progress:window.__progress,results:window.__results}")
            if state["done"]:
                if state["fatal"]:
                    raise RuntimeError(state["fatal"])
                results = state["results"]
                break
            progress = state.get("progress")
            if progress and progress != last_progress:
                print(f"[PROGRESS] pages={progress.get('done')}/{progress.get('total')} "
                      f"page={progress.get('page')} bit={progress.get('bit')}", flush=True)
                last_progress = progress
            time.sleep(0.25)
        else:
            raise TimeoutError(f"canvas run timed out for {len(page_ids)} pages")
    finally:
        browser.quit()
    return results


def run_one_bit(bit: int, pages: list[dict]) -> list[dict]:
    runner = build_bit_runner(bit, pages)
    browser = driver()
    try:
        browser.get(runner.resolve().as_uri())
        deadline = time.monotonic() + max(300, 120 * len(pages))
        last_done = -1
        while time.monotonic() < deadline:
            state = browser.execute_script(
                "return {done:window.__done,fatal:window.__fatal,"
                "progress:window.__progress,results:window.__results}")
            if state["done"]:
                if state["fatal"]:
                    raise RuntimeError(state["fatal"])
                return state["results"]
            done = state.get("progress", {}).get("done", 0)
            if done != last_done:
                print(f"[BIT {bit}] {done}/{len(pages)} pages", flush=True)
                last_done = done
            time.sleep(0.25)
        raise TimeoutError(f"bit {bit} timed out")
    finally:
        browser.quit()


def run_sequential_bits(limit: int) -> list[dict]:
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    pages = manifest["pages"][:limit]
    by_bit = []
    for bit in range(7):
        bit_rows = run_one_bit(bit, pages)
        if len(bit_rows) != len(pages):
            raise RuntimeError(f"bit {bit}: expected {len(pages)} rows, got {len(bit_rows)}")
        by_bit.append({row["page_id"]: row for row in bit_rows})
        (OUT / f"n{limit:03d}_bit_{bit}_checkpoint.json").write_text(
            json.dumps(bit_rows, indent=2), encoding="utf-8")
    results = []
    for page in pages:
        signals = [by_bit[bit][page["page_id"]] for bit in range(7)]
        bits = [1 if signal["received"] else 0 for signal in signals]
        code = sum(value << bit for bit, value in enumerate(bits))
        results.append({**page, "bits_lsb_first": bits, "code": code,
                        "signals": signals, "correct": code == page["expected_code"]})
    return results


def run_dynamic_chunk(pages: list[dict], kernel_mode: str,
                      device_scale_factor: float | None = None) -> list[dict]:
    """Evaluate one bounded chunk in a fresh Chrome process."""
    runner = build_dynamic_runner(pages, kernel_mode)
    try:
        browser = driver(device_scale_factor)
    except BaseException:
        runner.unlink(missing_ok=True)   # never leave a generated runner in the evidence directory
        raise
    try:
        browser.get(runner.resolve().as_uri())
        observed_dpr = float(browser.execute_script("return window.devicePixelRatio"))
        if (device_scale_factor is not None
                and abs(observed_dpr - device_scale_factor) > 1e-6):
            raise RuntimeError(
                f"requested DPR {device_scale_factor:g}, Chrome reported {observed_dpr:g}")
        deadline = time.monotonic() + max(300, 180 * len(pages))
        last_progress = None
        while time.monotonic() < deadline:
            state = browser.execute_script(
                "return {done:window.__done,fatal:window.__fatal,"
                "progress:window.__progress,results:window.__results}")
            if state["fatal"]:
                raise RuntimeError(state["fatal"])
            progress = state.get("progress")
            if progress and progress != last_progress:
                print(f"[PROGRESS] chunk={progress.get('done')}/{progress.get('total')} "
                      f"page={progress.get('page')} bit={progress.get('bit')}", flush=True)
                last_progress = progress
            if state["done"]:
                results = state.get("results") or []
                for result in results:
                    result["device_pixel_ratio"] = observed_dpr
                return results
            time.sleep(0.25)
        raise TimeoutError(f"dynamic chunk of {len(pages)} pages timed out")
    finally:
        browser.quit()
        # The runner is a generated page inside the population directory, so
        # leaving it behind gets it copied into the artifact repo -- and at
        # --batch-size 1 that is one 2.4 MB file per page. Chrome has released
        # it by the time quit() returns.
        runner.unlink(missing_ok=True)


def run_dynamic(limit: int, kernel_mode: str, batch_size: int) -> list[dict]:
    """Evaluate with resumable checkpoints and a fresh browser per page batch."""
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    pages = manifest["pages"][:limit]
    checkpoint = OUT / f"n{limit:03d}_{kernel_mode}_checkpoint.json"
    results = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    if results:
        expected_ids = [page["page_id"] for page in pages[:len(results)]]
        if [row["page_id"] for row in results] != expected_ids:
            raise RuntimeError(f"checkpoint {checkpoint.name} is not a prefix of this run")
        print(f"[RESUME] {len(results)}/{limit} pages from {checkpoint.name}", flush=True)
    while len(results) < limit:
        chunk = pages[len(results):min(limit, len(results) + batch_size)]
        chunk_results = run_dynamic_chunk(chunk, kernel_mode)
        if len(chunk_results) != len(chunk):
            raise RuntimeError(f"expected {len(chunk)} chunk rows, got {len(chunk_results)}")
        results.extend(chunk_results)
        checkpoint.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] {len(results)}/{limit} pages", flush=True)
    return results


def save_results(results: list[dict], label: str) -> dict:
    exact = sum(row["correct"] for row in results)
    bit_correct = sum(sum(a == b for a, b in zip(
        row["bits_lsb_first"], row["expected_bits_lsb_first"])) for row in results)
    positive = [row for row in results if row["expected_code"] != 0]
    none = [row for row in results if row["expected_code"] == 0]
    summary = {
        "label": label, "n_pages": len(results),
        "exact_code_correct": exact,
        "exact_code_accuracy": exact / len(results),
        "bit_correct": bit_correct, "bit_total": 7 * len(results),
        "bit_accuracy": bit_correct / (7 * len(results)),
        "positive_pages": len(positive),
        "positive_exact_accuracy": (sum(row["correct"] for row in positive) / len(positive)
                                    if positive else None),
        "none_pages": len(none),
        "none_exact_accuracy": (sum(row["correct"] for row in none) / len(none)
                                if none else None),
        "false_none": sum(row["expected_code"] != 0 and row["code"] == 0 for row in results),
        "false_positive_code": sum(row["expected_code"] == 0 and row["code"] != 0 for row in results),
        "wrong_nonzero_code": sum(row["expected_code"] != 0 and row["code"] not in
                                  (0, row["expected_code"]) for row in results),
    }
    (OUT / f"{label}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / f"{label}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT / f"{label}_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["page_id", "expected_word", "expected_code",
                                                     "code", "correct", "expected_bits_lsb_first",
                                                     "bits_lsb_first"])
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    return summary


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="fresh working/output directory; frozen model inputs are copied")
    parser.add_argument("--smoke", action="store_true", help="run one page only")
    parser.add_argument("--page", type=int, default=0)
    parser.add_argument("--limit", type=int, help="evaluate the first N pages")
    parser.add_argument("--kernel-mode", choices=("split7x9", "full28"), default="full28")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="pages per fresh Chrome process (default: 10)")
    args = parser.parse_args()
    if args.out:
        import shutil
        destination=args.out.resolve()
        if destination.exists():raise RuntimeError("Use fresh output")
        shutil.copytree(OUT,destination)
        OUT=destination
    if args.smoke:
        results = run_pages([args.page])
        print(json.dumps(save_results(results, f"smoke_page_{args.page:04d}"), indent=2))
    elif args.limit:
        if args.batch_size < 1:
            raise SystemExit("--batch-size must be positive")
        results = run_dynamic(args.limit, args.kernel_mode, args.batch_size)
        print(json.dumps(save_results(
            results, f"n{args.limit:03d}_{args.kernel_mode}"), indent=2))
    else:
        raise SystemExit("use --smoke --page N or --limit N")


if __name__ == "__main__":
    main()
