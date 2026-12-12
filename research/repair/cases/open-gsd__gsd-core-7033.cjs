const assert = require('node:assert/strict'),fs=require('node:fs')
const src=fs.readFileSync('src/verify.cts','utf8')
const part=src.slice(src.indexOf('const isProbableProjectFile ='),src.indexOf('const filesToCheck ='))
const probe=new Function('content','projectRoot','tryWithinRootLexical',require('node:module').stripTypeScriptTypes(part)+';return [...mentionedFiles]')
function check(text,expected){assert.deepEqual(probe(text,'/repo',x=>x),expected)}
check('Changed `src/a.py src/b.py`',['src/a.py','src/b.py'])
check('Changed `docs/My Notes.md`',['docs/My Notes.md'])
check('Changed `src/a.py, src/b.py`',['src/a.py','src/b.py'])
check('Will create `src/a.py src/b.py`',[])
