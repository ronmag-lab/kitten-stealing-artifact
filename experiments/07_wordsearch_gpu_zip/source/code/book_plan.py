from pathlib import Path
import numpy as np
from common import load
BANK=Path(__file__).resolve().parent/"bank/selected_ground_truth.json"


GEOMETRY = r'''
const vocab=new Set(arguments[0]),rows=[];
for(const chapter of document.querySelectorAll('.chapter')){
 const walk=document.createTreeWalker(chapter,NodeFilter.SHOW_TEXT);
 for(let node;(node=walk.nextNode());){
  if(['SCRIPT','STYLE'].includes(node.parentElement.tagName))continue;
  const re=/[A-Za-z]+(?:['\u2019][A-Za-z]+)*/g;let m;
  while((m=re.exec(node.textContent))){
   const range=document.createRange();range.setStart(node,m.index);range.setEnd(node,m.index+m[0].length);
   const b=range.getBoundingClientRect();if(!b.width||!b.height)continue;
   const s=getComputedStyle(node.parentElement);
   rows.push([m[0],b.left,b.top+scrollY,b.right,b.bottom+scrollY,
     vocab.has(m[0])?[s.fontFamily,s.fontSize,s.fontWeight,s.fontStyle]:null]);
  }
 }
}
return {rows,url:location.href,viewport:[innerWidth,innerHeight],dpr:devicePixelRatio,
 font:getComputedStyle(document.body).font,body_font:getComputedStyle(document.body).fontFamily,
 root_background:getComputedStyle(document.documentElement).backgroundColor,body_background:getComputedStyle(document.body).backgroundColor,
 chapter_count:document.querySelectorAll('.chapter').length,scrollY};
'''

def normalize(word):
    return word.casefold().replace('\u2019', "'")

def map_bank(data):
    rows=data['rows']
    text=' '+' '.join(normalize(r[0]) for r in rows)+' '
    starts=[];offset=1
    for row in rows:
        starts.append(offset);offset+=len(normalize(row[0]))+1
    lookup={position:i for i,position in enumerate(starts)}
    bank=load(BANK)['pages'];plan=[]
    for page in bank:
        matches=[];used=None;canonical_offset=0
        # Longest prefix first; deterministic text-only fallback, never model-based.
        for length in [32,24,16,12,8]:
            tokens=page['locator_prefix_tokens'][:length]
            needle=' '+' '.join(normalize(w) for w in tokens)+' '
            positions=[];at=0
            while True:
                at=text.find(needle,at)
                if at<0:break
                if at+1 in lookup:positions.append(lookup[at+1])
                at+=1
            if len(positions)==1:matches=positions;used=length;break
        if not matches:
            # Editions contain occasional spelling/hyphenation differences.
            # Match a later unique text window in the SAME original page.
            original_words=[w['word'] for w in page['word_annotations']]
            for skip in range(1,65):
                for length in [32,24,16,12,8]:
                    needle=' '+' '.join(normalize(w) for w in original_words[skip:skip+length])+' '
                    at=text.find(needle)
                    if at>=0 and text.find(needle,at+1)<0 and at+1 in lookup:
                        matches=[lookup[at+1]];used=length;canonical_offset=skip;break
                if matches:break
        item=dict(index=page['index'],original_page_id=page['page_id'],original_expected_word=page['expected_word'],
                  original_expected_code=page['expected_code'],prefix_tokens=page['locator_prefix_tokens'],
                  status='MAPPED' if matches else 'UNMAPPED')
        if matches:
            token_index=matches[0]
            # Align the first source token to its canonical y, using normal scroll only.
            original_y=page['word_annotations'][canonical_offset]['bbox']['y']
            y=max(0,int(rows[token_index][2]-original_y))
            item.update(live_token_index=token_index,prefix_match_tokens=used,requested_scroll_y=y,
                        canonical_anchor_offset=canonical_offset,
                        anchor_token_top=rows[token_index][2],canonical_anchor_y=original_y)
        plan.append(item)
    return plan

def resolve_unambiguous_views(plan,data,codes):
    """Text/layout-only positioning of each fixed source case, before outputs.

    Preserve its expected single target/no-target semantics, using the nearest
    full viewport within800px of its source-text anchor. Never replace a case.
    """
    hits=[(i,r) for i,r in enumerate(data['rows']) if r[0] in codes and r[3]>0 and r[1]<600]
    for item in plan:
        if item['status']!='MAPPED':continue
        base=item['requested_scroll_y'];candidates={base}
        for _,r in hits:
            if abs(r[2]-base)<1700:
                candidates.update([max(0,int(np.ceil(r[4]))),max(0,int(np.floor(r[2]-800)))])
        choices=[]
        expected=item['original_expected_word']
        for y in candidates:
            if abs(y-base)>800:continue
            actual=truth_at(data,y,codes)
            if actual['unique_word_decodable'] and actual['unique_word']==expected:
                choices.append((abs(y-base),y,actual))
        item['initial_source_scroll_y']=base
        if choices:
            _,y,actual=min(choices,key=lambda r:(r[0],r[1]))
            item.update(requested_scroll_y=y,truth=actual,positioning_shift_px=y-base,
                        eligibility='Nearest text/layout-only unambiguous viewport within800px of same original passage; expected label preserved')
        else:
            item.update(truth=truth_at(data,base,codes),eligibility='UNRESOLVED; no eligible same-label viewport within800px; case retained')

def truth_at(data,y,codes):
    full=[];partial=[];unsupported=[]
    for row in data['rows']:
        word,left,top,right,bottom,style=row
        if word not in codes or bottom<=y or top>=y+800 or right<=0 or left>=600:continue
        if left<0 or right>600 or top<y or bottom>y+800:partial.append(word)
        else:
            full.append(word)
            if style[1]!='16px' or style[2] not in ['400','normal'] or style[3]!='normal':unsupported.append(word)
    words=sorted(set(full));code=0
    for word in words:code|=codes[word]
    return dict(words=words,partial=partial,unsupported=unsupported,or_code=code,
                unique_word_decodable=len(words)<=1 and not partial and not unsupported,
                unique_word=words[0] if len(words)==1 else '' if not words else None)
