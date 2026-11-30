const ROOT=new URL('./',self.location.href),VERSION='e60bc0c7afe8e019',CACHE='mtp-comparison-'+VERSION;
let manifestPromise;const loading=new Map();
const manifest=()=>manifestPromise??=(fetch(new URL('assets-manifest.json',ROOT),{cache:'no-store'}).then(r=>{if(!r.ok)throw Error('Asset index unavailable');return r.json()}));
self.addEventListener('install',event=>{event.waitUntil(self.skipWaiting())});
self.addEventListener('activate',event=>{event.waitUntil((async()=>{for(const key of await caches.keys())if(key.startsWith('mtp-comparison-')&&key!==CACHE)await caches.delete(key);await self.clients.claim()})())});
async function unpack(pack){
 if(loading.has(pack))return loading.get(pack);
 const promise=(async()=>{const response=await fetch(new URL(pack,ROOT));if(!response.ok)throw Error('Asset bundle unavailable');const text=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).text();return JSON.parse(text)})();
 loading.set(pack,promise);try{const bundle=await promise;while(loading.size>3){const oldest=loading.keys().next().value;if(oldest===pack)break;loading.delete(oldest)}return bundle}catch(e){loading.delete(pack);throw e}
}
async function assetResponse(key){
 const index=await manifest(),entry=index.paths[key];if(!entry)return null;
 const url=new URL(key,ROOT),cache=await caches.open(CACHE),hit=await cache.match(url.href);if(hit)return hit;
 const bundle=await unpack(entry.pack),encoded=bundle[entry.id];if(!encoded)throw Error('Missing asset');
 const raw=atob(encoded),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
 if(bytes.length!==entry.size)throw Error('Asset length mismatch');
 const response=new Response(bytes,{status:200,headers:{'Content-Type':entry.mime,'Content-Length':String(bytes.length),'Cache-Control':'public,max-age=31536000,immutable'}});
 try{await cache.put(url.href,response.clone())}catch(e){/* A full browser cache must not prevent viewing the figure. */}return response;
}
self.addEventListener('fetch',event=>{
 const url=new URL(event.request.url);if(event.request.method!=='GET'||url.origin!==ROOT.origin||!url.pathname.startsWith(ROOT.pathname))return;
 let key=decodeURIComponent(url.pathname.slice(ROOT.pathname.length));if(!key||key==='main_outcomes_comparison.html')key='index.html';
 if(key.startsWith('assets/')||key==='sw.js'||key==='assets-manifest.json')return;
 event.respondWith((async()=>{try{return (await assetResponse(key))??await fetch(event.request)}catch(e){return new Response('그림을 불러오지 못했어요. 새로고침해 주세요.',{status:503,headers:{'Content-Type':'text/plain;charset=utf-8'}})}})());
});
