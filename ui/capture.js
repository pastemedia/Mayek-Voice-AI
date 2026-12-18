class Capture extends AudioWorkletProcessor {
  constructor(){super();this.buffer=new Float32Array(1600);this.pos=0;
    this.port.onmessage=()=>{this.port.postMessage(this.buffer.slice(0,this.pos));this.port.postMessage(null)}}
  process(inputs){
    for(const sample of inputs[0][0]||[]){
      this.buffer[this.pos++]=sample;
      if(this.pos===this.buffer.length){this.port.postMessage(this.buffer);this.pos=0}
    }
    return true;
  }
}
registerProcessor('capture',Capture);
