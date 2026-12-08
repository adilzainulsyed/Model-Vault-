# ModelVault frontend

React, TypeScript, Vite, Tailwind CSS, Axios, React Router, Recharts, and Lucide React dashboard for the ModelVault FastAPI service.

## Run locally

From PowerShell:

```powershell
cd C:\path\to\Model-Vault-\frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Set `VITE_API_BASE_URL` in `.env.local` if the API is not at `http://127.0.0.1:8000`. Open the Vite URL (normally `http://localhost:5173`); the backend currently allows that development origin.

## Production checks

```powershell
npm run lint
npm run build
```

## Structure

- `src/services/api.ts` centralizes Axios configuration and API error handling.
- `src/context/AppDataContext.tsx` shares history, benchmark, connection, and cached request-detail data across routes.
- `src/components/layout` contains the persistent responsive shell.
- `src/components/dashboard`, `src/components/history`, and `src/components/ui` contain reusable dashboard components.
- `src/pages` contains the Overview, Unlearning, History, request detail, Analytics, and System Status views.
- `src/types/api.ts` models the response structures returned by the existing FastAPI endpoints.
