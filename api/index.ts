import { createApiApp } from '../server/app.js';

export const config = {
  maxDuration: 60,
};

const app = createApiApp();

export default app;
