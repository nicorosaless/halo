const assert = require('node:assert/strict')
global.window={VSC:{logger:{verbose(){}},stateManager:{getControlledElements:()=>[{}]}}}
require('node:vm').runInThisContext(require('node:fs').readFileSync('src/utils/event-manager.js','utf8'))
let actions=0
const manager=Object.assign(Object.create(window.VSC.EventManager.prototype),{
 arbitration:{classifier:{observeInput(){}}},findMatchingBinding:()=>({action:'faster'}),
 actionHandler:{runAction(){actions++}},config:{settings:{exclusiveKeys:false}}
})
const host={nodeName:'DIV',tagName:'DIV'},input={nodeName:'INPUT',tagName:'INPUT'}
for(const [i,[target,path,expected]] of [[host,[input,host],0],[input,null,0],[host,[host],1],[host,[],2]].entries()){
 manager.handleKeydown({target,key:'s',code:'KeyS',timeStamp:i,type:'keydown',composedPath:path?()=>path:undefined})
 assert.equal(actions,expected)
}
