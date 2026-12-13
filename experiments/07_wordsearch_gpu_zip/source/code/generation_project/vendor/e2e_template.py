INNER_JS='\nconst params = new URLSearchParams(location.search);\nconst page = Math.max(0, Math.min(99, Number(params.get(\'page\')) || 0));\nconst layer = document.getElementById(\'lyr\'), amp = document.getElementById(\'amp\');\nconst target = document.querySelector(\'iframe.ti\');\nconst selector = document.querySelector(\'#amplify-pipeline [result="decisionPixel"]\');\nconst polarity = document.querySelector(\'#amplify-pipeline [result="polarity"]\');\nconst bands = [0,114,229,343,457,571,686,800];\nconst native = \'1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 1 0\';\nconst flipped = \'-1 0 0 0 1  0 -1 0 0 1  0 0 -1 0 1  0 0 0 1 0\';\nfunction activate() {layer.style.backdropFilter=\'url(#combined)\'; layer.style.webkitBackdropFilter=\'url(#combined)\';}\nfunction refreshAmp() {\n    amp.style.backdropFilter=\'none\'; amp.style.webkitBackdropFilter=\'none\'; void amp.offsetHeight;\n    amp.style.backdropFilter=\'url(#amplify-pipeline)\'; amp.style.webkitBackdropFilter=\'url(#amplify-pipeline)\';\n}\nfunction setBit(bit) {\n    // The canonical terminal floods each stripe. Select its interior device pixel,\n    // move it to (0,0), then tile without recomputing or changing a detector.\n    selector.setAttribute(\'dy\', -Math.floor((bands[bit]+bands[bit+1])/2) / dpr);\n    polarity.setAttribute(\'values\', native); refreshAmp();\n}\naddEventListener(\'message\', e => {\n    if (e.source !== parent || e.origin !== location.origin || !e.data) return;\n    if (e.data.type === \'selectBit\' && Number.isInteger(e.data.bit) && e.data.bit >= 0 && e.data.bit < 7) {\n        setBit(e.data.bit);\n        requestAnimationFrame(() => requestAnimationFrame(() => parent.postMessage({type:\'bit-selected\',bit:e.data.bit},location.origin)));\n    } else if (e.data.type === \'setColor\' && [\'native\',\'flipped\'].includes(e.data.state)) {\n        polarity.setAttribute(\'values\', e.data.state === \'native\' ? native : flipped);\n        layer.style.backdropFilter=\'none\'; layer.style.webkitBackdropFilter=\'none\'; void layer.offsetHeight;\n        activate(); refreshAmp();\n        requestAnimationFrame(() => requestAnimationFrame(() => parent.postMessage({type:\'settled\'},location.origin)));\n    }\n});\ntarget.addEventListener(\'load\', () => {\n    setTimeout(() => {activate(); setTimeout(() => {\n        setBit(0); parent.postMessage({type:\'ready\'},location.origin);\n    },3500);},5000);\n}, {once:true});\ntarget.src = \'http://127.0.0.1:8872/frame/\' + page;\n'

def inner_page(defs, live_text=False):
    amplifier = '''<filter id="amplify-pipeline" x="0" y="0" width="${2000/dpr}" height="${2000/dpr}"
        filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse" color-interpolation-filters="sRGB">
        <feOffset in="SourceGraphic" dx="0" dy="${-57/dpr}" x="0" y="0"
          width="${1/dpr}" height="${1/dpr}" result="decisionPixel"/>
        <feTile in="decisionPixel" result="tile"/>
        <feColorMatrix in="tile" result="polarity" type="matrix"
          values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 1 0"/>
        </filter>'''
    return '''<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Gutenberg 127-word encoder E2E</title><style>
html,body{margin:0;padding:0;background:#000;overflow:hidden}
#stage,#source-clip,#lyr{position:absolute;left:0;top:0;width:calc(600px / var(--dpr));height:calc(800px / var(--dpr))}
#source-clip{overflow:hidden}
.ti{position:absolute;left:0;top:0;width:600px;height:800px;zoom:calc(1 / var(--dpr));image-rendering:pixelated;display:block;border:none}
#lyr,#amp{background:transparent;pointer-events:none;isolation:isolate;contain:layout paint;will-change:transform}
#amp{position:absolute;left:0;top:0;width:2000px;height:2000px}
</style></head><body><div id="svg-defs-container"></div>
<div id="stage"><div id="source-clip"><iframe class="ti" scrolling="no"></iframe></div><div id="lyr"></div><div id="amp"></div></div>
<script>
const dpr = window.devicePixelRatio || 1;
document.documentElement.style.setProperty('--dpr', dpr);
document.getElementById('svg-defs-container').innerHTML = `<svg width="0" height="0" xmlns="http://www.w3.org/2000/svg"><defs>''' + defs + amplifier + '''</defs></svg>`;
''' + (INNER_JS if not live_text else INNER_JS.replace("target.addEventListener('load', () => {",
    "addEventListener('message', e => {\n"
    "    if (e.source !== target.contentWindow || e.origin !== 'http://127.0.0.1:8872' || e.data?.type !== 'victim-text-ready') return;\n"
    "    if (window.__victimReady) return; window.__victimReady = true;").replace("}, {once:true});", "});")) + '\n</script></body></html>'
