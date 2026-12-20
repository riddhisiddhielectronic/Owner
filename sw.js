// Service Worker for Riddhi Siddhi Electronic Apps (Store, Owner Dashboard, Billing POS)
// Satisfies PWA WebAPK installability (fetch handler + offline shell fallback) & mobile notifications

const PWA_SHELL_CACHE = 'rsm-pwa-shell-v17';
const SHELL_URLS = [
    './index.html',
    './owner.html',
    './billing.html',
    './manifest.json',
    './manifest-owner.json',
    './manifest-billing.json',
    './icon-192.png',
    './icon-512.png',
    './logo.jpg',
    './owner_logo.jpg',
    './logo_data.js',
    './photo_match_engine.js',
    './firebase_service.js'
];

self.addEventListener('install', (event) => {
    self.skipWaiting();
    event.waitUntil(
        caches.open(PWA_SHELL_CACHE)
            .then((cache) => Promise.allSettled(SHELL_URLS.map((u) => cache.add(new Request(u, { cache: 'reload' })))))
            .catch(() => {})
    );
});

self.addEventListener('activate', (event) => {
    event.waitUntil(
        caches.keys()
            .then((keys) => Promise.all(keys.filter((k) => k !== PWA_SHELL_CACHE).map((k) => caches.delete(k))))
            .then(() => self.clients.claim())
    );
});

self.addEventListener('fetch', (event) => {
    const req = event.request;
    if (!req || req.method !== 'GET') return;
    let url;
    try {
        url = new URL(req.url);
    } catch (e) {
        return;
    }
    if (url.origin !== self.location.origin) return;

    // Network-First for HTML navigations so live deploys are always fresh while offline shell works for PWA install checks
    if (req.mode === 'navigate') {
        event.respondWith(
            fetch(req).then((networkResp) => {
                if (networkResp && networkResp.ok) {
                    const copy = networkResp.clone();
                    caches.open(PWA_SHELL_CACHE).then((c) => c.put(req, copy)).catch(() => {});
                }
                return networkResp;
            }).catch(async () => {
                const cached = await caches.match(req, { ignoreSearch: true });
                if (cached) return cached;
                const p = (url.pathname || '').toLowerCase();
                if (p.includes('owner')) return (await caches.match('./owner.html')) || Response.error();
                if (p.includes('billing')) return (await caches.match('./billing.html')) || Response.error();
                return (await caches.match('./index.html')) || Response.error();
            })
        );
    }
});

self.addEventListener('notificationclick', (event) => {
    event.notification.close();
    const productId = event.notification.data ? event.notification.data.productId : null;
    const action = event.action;

    event.waitUntil(
        clients.matchAll({ type: 'window', includeUncontrolled: true }).then((clientList) => {
            for (let i = 0; i < clientList.length; i++) {
                const client = clientList[i];
                if ('focus' in client) {
                    client.focus();
                    client.postMessage({
                        type: 'NOTIFICATION_CLICK',
                        productId: productId,
                        action: action
                    });
                    return;
                }
            }
            if (clients.openWindow) {
                const targetUrl = productId ? `index.html?openProduct=${productId}` : 'index.html';
                return clients.openWindow(targetUrl);
            }
        })
    );
});
