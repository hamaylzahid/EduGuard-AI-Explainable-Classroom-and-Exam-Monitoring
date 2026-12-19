# EduGuard AI — React frontend

Same look, same backend, same API calls as the old HTML site. Rebuilt in React with a shared layout,
route guards (teacher / developer), automatic cleanup of cameras, timers and sockets, and per-page code splitting.

## Option A — no tools needed (fastest)
Use the ready build: replace the contents of `backend/frontend/` with the contents of `frontend_built/`
(index.html + assets/). Open http://127.0.0.1:8000/frontend/index.html — nothing else changes.

## Option B — edit the source
Needs Node 18+.
    npm install
    npm run build      # writes ./dist  -> copy its CONTENTS into backend/frontend/
    npm run dev        # http://127.0.0.1:5173 with live reload (API stays on :8000; uvicorn must be running)

## Structure
    src/lib/        api.js (every backend call), router.jsx (hash router), auth.jsx, hooks.js
    src/components/ Layout.jsx (teacher shell + developer shell), ui.jsx, ChatbotWidget.jsx
    src/pages/      one file per page; dashboard/ attendance/ developer/ hold their helpers
    src/styles/     style.css + dev.css (unchanged colours) and pages/*.css (per-page styles)
    src/routes.js   the route table (path, guard, shell, body class)

Addresses look like http://127.0.0.1:8000/frontend/index.html#/classes (hash routing — no server config needed).
The backend is untouched. If you add a page: create it in src/pages, add one line to src/routes.js.
