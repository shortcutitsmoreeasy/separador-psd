// Adaptaciones para pantalla tactil y para Android
(()=>{
if(window.__android)return;window.__android=1;
navigator.clipboard||Object.defineProperty(navigator,'clipboard',{value:{}});
navigator.clipboard.writeText=t=>{Android.copiarTexto(t);return Promise.resolve()};
// copiar imagen = abrir "Compartir" para mandarla a Gemini
if(typeof copia=='function')copia=async b=>{try{const im=await b['image/png'];const u=await new Promise((ok,mal)=>{const r=new FileReader;r.onload=()=>ok(r.result);r.onerror=mal;r.readAsDataURL(im)});Android.compartirImagen(u);return 1}catch(e){return 0}};
// dos dedos: acercar y mover la vista
const dedos=new Map();let antes=null,dos=false;
const medida=()=>{const[a,b]=[...dedos.values()],r=C.getBoundingClientRect();return{x:(a[0]+b[0])/2-r.left,y:(a[1]+b[1])/2-r.top,d:Math.hypot(a[0]-b[0],a[1]-b[1])||1}};
const frena=e=>{e.stopImmediatePropagation();e.preventDefault()};
addEventListener('pointerdown',e=>{if(e.target!==C||e.pointerType!='touch')return;dedos.set(e.pointerId,[e.clientX,e.clientY]);if(dedos.size==2){dos=true;cur=null;pan=null;if(typeof arr!='undefined')arr=null;antes=medida();pinta()}if(dos)frena(e)},true);
addEventListener('pointermove',e=>{if(!dedos.has(e.pointerId))return;dedos.set(e.pointerId,[e.clientX,e.clientY]);if(!dos)return;frena(e);if(dedos.size!=2)return;const m=medida(),f=m.d/antes.d;ox=m.x-(antes.x-ox)*f;oy=m.y-(antes.y-oy)*f;z*=f;antes=m;pinta()},true);
for(const t of['pointerup','pointercancel'])addEventListener(t,e=>{if(!dedos.delete(e.pointerId))return;if(dos)frena(e);if(!dedos.size)dos=false},true);
})();
