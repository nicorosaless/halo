const assert = require('node:assert/strict'), fs = require('node:fs')
const src = fs.readFileSync('src/views/GrampsjsViewPlaces.js','utf8')
const cls = src.slice(src.indexOf('export class ')+7,src.indexOf('window.customElements.define'))
const View = new Function('GrampsjsViewObjectsBase','prettyTimeDiffTimestamp',cls+';return GrampsjsViewPlaces')(class {},()=>0)
const view = Object.assign(Object.create(View.prototype),{appState:{i18n:{lang:'nl'}},_: x=>x==='Village'?'Dorp':x})
for(const [value,expected] of [['Village','Dorp'],[{string:'Village'},'Dorp'],['Custom','Custom'],[null,'']]){
 const out=view._formatRow({name:{value:'Utrecht'},place_type:value,change:0})
 assert.equal(out.title,'Utrecht')
 assert.equal(out.type,expected)
}
