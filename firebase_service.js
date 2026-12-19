// Firebase Service & Owner Security for Rk Mart
const firebaseConfig = {
    authDomain: "gen-lang-client-0286589168.firebaseapp.com",
    projectId: "gen-lang-client-0286589168",
    storageBucket: "gen-lang-client-0286589168.firebasestorage.app",
    messagingSenderId: "916915093288",
    appId: "1:916915093288:web:b93135518742b9e8385a1d"
};

const DB_ID = "ai-studio-android-flipcart-5a50d2f2-d305-4ce8-b663-3aebc46e7ae1";
if (typeof window !== "undefined") {
    window.__rkFirebaseConfig = firebaseConfig;
    window.__rkFirestoreDbId = DB_ID;
}

async function loadFirebaseModules() {
    const cdnPairs = [
        [
            "https://www.gstatic.com/firebasejs/10.7.1/firebase-app.js",
            "https://www.gstatic.com/firebasejs/10.7.1/firebase-firestore.js"
        ],
        [
            "https://cdn.jsdelivr.net/npm/firebase@10.7.1/firebase-app.js/+esm",
            "https://cdn.jsdelivr.net/npm/firebase@10.7.1/firebase-firestore.js/+esm"
        ]
    ];
    let lastErr = null;
    for (const [appUrl, fsUrl] of cdnPairs) {
        try {
            const [appMod, fsMod] = await Promise.all([
                import(appUrl),
                import(fsUrl)
            ]);
            if (appMod && fsMod && typeof appMod.initializeApp === "function") {
                return { appMod, fsMod };
            }
        } catch (err) {
            lastErr = err;
            console.warn("Firebase CDN load attempt failed:", appUrl, err);
        }
    }
    throw lastErr || new Error("Unable to load Firebase SDK");
}

async function initRkFirebase() {
    if (window.fs && window.fs.ready && window.fs.db) return window.fs;

    const { appMod, fsMod } = await loadFirebaseModules();
    const {
        initializeApp,
        getApps,
        getApp
    } = appMod;
    const {
        getFirestore,
        initializeFirestore,
        persistentLocalCache,
        persistentMultipleTabManager,
        collection,
        doc,
        getDoc,
        getDocFromServer,
        getDocs,
        getDocsFromServer,
        setDoc,
        addDoc,
        updateDoc,
        deleteDoc,
        onSnapshot,
        query,
        where,
        orderBy,
        limit,
        serverTimestamp
    } = fsMod;

    const app = (typeof getApps === "function" && getApps().length > 0)
        ? getApp()
        : initializeApp(firebaseConfig);

    let db;
    try {
        db = initializeFirestore(app, {
            localCache: persistentLocalCache({ tabManager: persistentMultipleTabManager() }),
            experimentalAutoDetectLongPolling: true
        }, DB_ID);
    } catch (e) {
        try {
            db = initializeFirestore(app, {
                experimentalAutoDetectLongPolling: true
            }, DB_ID);
        } catch (e2) {
            db = getFirestore(app, DB_ID);
        }
    }

    async function getDocsFresh(qRef) {
        try {
            return await getDocsFromServer(qRef);
        } catch (e) {
            return await getDocs(qRef);
        }
    }

    async function getDocFresh(docRef) {
        try {
            return await getDocFromServer(docRef);
        } catch (e) {
            return await getDoc(docRef);
        }
    }

    window.fs = {
        app,
        db,
        collection,
        doc,
        getDoc,
        getDocFromServer,
        getDocFresh,
        getDocs,
        getDocsFromServer,
        getDocsFresh,
        setDoc,
        addDoc,
        updateDoc,
        deleteDoc,
        onSnapshot,
        query,
        where,
        orderBy,
        limit,
        serverTimestamp,
        ready: true
    };
    window.__rkFirebaseLoadError = null;

    try {
        window.dispatchEvent(new CustomEvent('rk-firebase-ready'));
    } catch (e) {}

    console.log("Firebase & Owner Security Service Ready");
    return window.fs;
}

window.__rkFirebaseInitPromise = initRkFirebase().catch((err) => {
    window.__rkFirebaseLoadError = (err && err.message) ? err.message : String(err || 'Load error');
    console.error("Firebase init failed:", err);
    return null;
});
