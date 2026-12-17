# PromptVision AI — Image-to-Prompt Studio

PromptVision AI reverse-engineers uploaded images and image URLs into structured 7-layer visual specifications and reference-locked reconstruction prompts using Gemini Vision.

## Architecture

- **Frontend**: Vite + React 19 + TypeScript + Tailwind CSS (`src/`)
- **Backend API**: Express (`server/app.ts`)
  - **Local development / Node**: `server.ts` mounts the API routes and Vite/static frontend
  - **Vercel Production**: `api/index.ts` exposes all `/api/*` routes as a Vercel Serverless Function (`vercel.json`)

## Environment Variables

| Variable | Required | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | **Yes** | Server-side Google Gemini API key. Never prefix with `VITE_` or `NEXT_PUBLIC_`. |
| `GEMINI_MODEL` | No | Vision model override (default: `gemini-3.5-flash-lite`; also supports `gemini-3.8-flash`, `gemini-4-hydrogen`). |
| `GEMINI_IMAGE_MODEL` | No | Optional image-generation model for Mode B in-app image reconstruction (requires a billing-enabled Gemini API key). |

## Run Locally

1. Install dependencies:
   ```bash
   npm install
   ```
2. Copy `.env.example` to `.env.local` and set your real `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env.local
   ```
   *(Never commit `.env.local` to GitHub.)*
3. Start the development server:
   ```bash
   npm run dev
   ```
4. Build and test production locally:
   ```bash
   npm run build
   NODE_ENV=production npm start
   ```

## Deploy to Vercel

Local `.env.local` files are **not** uploaded to Vercel. You must configure environment variables in the Vercel Dashboard:

1. Open the [Vercel Dashboard](https://vercel.com/dashboard).
2. Select your **PromptVision AI** project.
3. Open **Settings**.
4. Open **Environment Variables**.
5. Add `GEMINI_API_KEY` with your actual Google AI Studio / Gemini API key.
6. Add `GEMINI_MODEL` if you want to override the default vision model (e.g. `gemini-3.5-flash-lite` or `gemini-3.8-flash`). Add `GEMINI_IMAGE_MODEL` only if you have a paid key with image-generation access.
7. Enable the variables for **Production**, **Preview**, and **Development** as appropriate.
8. Click **Save**.
9. **Redeploy** the application (Deployments -> `...` -> **Redeploy**) so the serverless functions pick up the new environment variables.
