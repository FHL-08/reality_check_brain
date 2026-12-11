const { app, BrowserWindow, dialog, ipcMain } = require('electron');
const { spawn } = require('child_process');
const fs = require('fs');
const http = require('http');
const net = require('net');
const path = require('path');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
let serverProc = null;
let mainWindow = null;
let isQuitting = false;
let backendExitError = null;

function parseCliArgs() {
  const rawArgs = process.argv.slice(app.isPackaged ? 1 : 2);
  let episodesDir = null;
  let smokeTest = false;
  for (const a of rawArgs) {
    if (a === '--smoke-test') {
      smokeTest = true;
    } else if (!a.startsWith('-')) {
      episodesDir = path.resolve(a);
    }
  }
  if (!episodesDir) {
    episodesDir = path.join(REPO_ROOT, 'out', 'episodes');
  }
  return { episodesDir, smokeTest };
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

function waitForServer(port, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  return new Promise((resolve, reject) => {
    const attempt = () => {
      if (backendExitError) {
        reject(backendExitError);
        return;
      }
      const req = http.get(`http://127.0.0.1:${port}/api/tasks`, (res) => {
        res.resume();
        if (res.statusCode === 200) {
          resolve();
        } else if (Date.now() < deadline) {
          setTimeout(attempt, 200);
        } else {
          reject(new Error(`Server returned HTTP ${res.statusCode}`));
        }
      });
      req.on('error', () => {
        if (backendExitError) {
          reject(backendExitError);
        } else if (Date.now() < deadline) {
          setTimeout(attempt, 200);
        } else {
          reject(new Error('Timed out waiting for RoboView backend server'));
        }
      });
    };
    attempt();
  });
}

function startBackend(episodesDir, port) {
  fs.mkdirSync(episodesDir, { recursive: true });
  backendExitError = null;
  const env = {
    ...process.env,
    MUJOCO_GL: process.env.MUJOCO_GL || 'egl',
    PYTHONPATH: REPO_ROOT,
  };
  const proc = spawn(
    'uv',
    ['run', 'python', 'tools/dashboard/serve.py', episodesDir, '--port', String(port)],
    {
      cwd: REPO_ROOT,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );
  proc.on('error', (err) => {
    backendExitError = new Error(`Failed to launch backend ('uv' on PATH?): ${err.message}`);
    if (serverProc === proc) serverProc = null;
  });
  proc.stdout.on('data', (d) => process.stdout.write(`[roboview-api] ${d}`));
  proc.stderr.on('data', (d) => process.stderr.write(`[roboview-api] ${d}`));
  proc.on('exit', (code, signal) => {
    if (serverProc === proc) serverProc = null;
    if (!isQuitting && code !== 0) {
      backendExitError = new Error(`Backend exited unexpectedly (code=${code}, signal=${signal})`);
      console.error(`[roboview] ${backendExitError.message}`);
    }
  });
  return proc;
}

function stopBackend() {
  isQuitting = true;
  if (serverProc && !serverProc.killed) {
    try {
      serverProc.kill('SIGTERM');
    } catch (_) {
      // ignore
    }
    serverProc = null;
  }
}

async function createWindow() {
  const { episodesDir, smokeTest } = parseCliArgs();
  const port = await getFreePort();
  const origin = `http://127.0.0.1:${port}`;
  serverProc = startBackend(episodesDir, port);
  await waitForServer(port);

  mainWindow = new BrowserWindow({
    title: 'RoboView',
    width: 1560,
    height: 960,
    minWidth: 1120,
    minHeight: 720,
    backgroundColor: '#0c0d10',
    autoHideMenuBar: true,
    show: !smokeTest,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  mainWindow.webContents.on('will-navigate', (event, url) => {
    if (!url.startsWith(origin)) {
      event.preventDefault();
    }
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  await mainWindow.loadURL(`${origin}/`);

  if (smokeTest) {
    // Wait briefly for initial episode list + first episode load
    await new Promise((r) => setTimeout(r, 1200));
    const info = await mainWindow.webContents.executeJavaScript(
      `({ title: document.title, taskTitle: document.getElementById('taskTitle')?.textContent, episodeCount: window.__dashboard?.state?.episodes?.length ?? 0, hasReplay: !!document.getElementById('view-replay'), hasInputs: !!document.getElementById('view-inputs'), hasPlanner: !!document.getElementById('view-planner'), isElectron: Boolean(window.roboview && window.roboview.isElectron) })`
    );
    console.log('ROBOVIEW_SMOKE_OK', JSON.stringify(info));
    stopBackend();
    app.exit(0);
  }
}

const { smokeTest: isSmoke } = parseCliArgs();
const gotLock = isSmoke ? true : app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  ipcMain.handle('roboview:pick-episodes-dir', async () => {
    if (!mainWindow) return null;
    const res = await dialog.showOpenDialog(mainWindow, {
      properties: ['openDirectory'],
    });
    if (res.canceled || !res.filePaths || !res.filePaths.length) return null;
    return res.filePaths[0];
  });

  app.whenReady().then(() => {
    createWindow().catch((err) => {
      console.error('[roboview] failed to start:', err);
      if (!isSmoke) {
        dialog.showErrorBox('RoboView Startup Error', err.message || String(err));
      }
      stopBackend();
      app.exit(1);
    });
  });

  app.on('before-quit', () => {
    stopBackend();
  });

  app.on('window-all-closed', () => {
    stopBackend();
    app.quit();
  });

  process.on('SIGINT', () => {
    stopBackend();
    app.quit();
  });

  process.on('SIGTERM', () => {
    stopBackend();
    app.quit();
  });
}
