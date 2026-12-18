'use strict';
function prepare(text, dict) {
  let s=text.normalize('NFC');
  for(const [a,b] of Object.entries(dict).sort((a,b)=>b[0].length-a[0].length))
    s=s.split(a).join(b);
  s=latinToMayek(s).replace(/[꯰-꯹꯫꯬]/g,c=>M_PUNCT[c]).replace(/[ꯀ-ꯪ꯭]+/g,word=>
    typeof adaptedScript==='function'?adaptedScript(word,'bengali'):mayekToBengali(word)).normalize('NFC')
    .replace(/য়/g,'য়').replace(/[।॥৷]/g,'.').replace(/[—–]/g,',')
    .replace(/[০-৯]/g,c=>String(c.charCodeAt(0)-2534))
    .replace(/(\d)[./-](?=\d)/g,'$1, ')
    .replace(/\d+/g,n=>[...n].map(d=>['শূন্য','অমা','অনী','অহুম','মরি','মঙা','তরুক','তরেৎ','নিপান','মাপল'][d]).join(' '))
    .replace(/[“”‘’"\u200b-\u200d]/g,'').replace(/[ \t]+/g,' ').trim();
  return s;
}
function segments(s) {
  const parts=[];
  for(const phrase of s.match(/[^.!?;\n]+[.!?;\n]*/g)||[]){
    let line='';
    for(const word of phrase.trim().split(/\s+/)){
      if(word.length>100) throw Error('Add spaces to words longer than 100 characters.');
      if(line && line.length+word.length>99){parts.push(line);line=''}
      line=(line+' '+word).trim();
    }
    if(line)parts.push(line);
  }
  return parts;
}
