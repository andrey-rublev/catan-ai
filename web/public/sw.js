// Keep only public artwork and recovery instructions. Games always need the server.
const cacheName = 'tidehold-offline-v1'
const assets = ['/offline.html', '/beacon.svg', '/sea.svg', '/crest.svg']

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(cacheName).then((cache) => cache.addAll(assets)))
})

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith('tidehold-offline-') && key !== cacheName) await caches.delete(key)
    }
    await self.clients.claim()
  })())
})

self.addEventListener('fetch', (event) => {
  const { request } = event
  const url = new URL(request.url)
  if (request.method !== 'GET' || url.origin !== self.location.origin) return
  const table = request.mode === 'navigate' && ['/', '/index.html'].includes(url.pathname)
  if (!table && !assets.includes(url.pathname)) return
  event.respondWith(fetch(request).catch(async () => {
    const cache = await caches.open(cacheName)
    return (await cache.match(table ? '/offline.html' : url.pathname)) || Response.error()
  }))
})
