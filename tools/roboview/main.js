const { app, BrowserWindow, dialog, ipcMain } = require('electron');
const { spawn } = require('child_process');
const fs = require('fs');
const http = require('http');
const net = require('net');
const path = require('path');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
let serverProc = null;
let mainWindow = null;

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
        if (Date.now() < deadline) {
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
  proc.stdout.on('data', (d) => process.stdout.write(`[roboview-api] ${d}`));
  proc.stderr.on('data', (d) => process.stderr.write(`[roboview-api] ${d}`));
  proc.on('exit', (code) => {
    if (serverProc === proc) serverProc = null;
    if (code && code !== 0) {
      console.error(`[roboview] backend exited with code ${code}`);
    }
  });
  return proc;
}

function stopBackend() {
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
  serverProc = startBackend(episodesDir, port);
  await waitForServer(port);

  mainWindow = new BrowserWindow({
    title: 'RoboView',
    width: 1560,
    height: 960,
    minWidth: 1120,
    minHeight: 720,
    backgroundColor: '#0f1729',
    autoHideMenuBar: true,
    show: !smokeTest,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.on('closed', () => {
    mainWindow = null;
  });

  await mainWindow.loadURL(`http://127.0.0.1:${port}/`);

  if (smokeTest) {
    const info = await mainWindow.webContents.executeJavaScript(
      `({ title: document.title, hasReplay: !!document.getElementById('view-replay'), hasInputs: !!document.getElementById('view-inputs'), hasPlanner: !!document.getElementById('view-planner'), isElectron: Boolean(window.roboview && window.roboview.isElectron) })`
    );
    console.log('ROBOVIEW_SMOKE_OK', JSON.stringify(info));
    stopBackend();
    app.exit(0);
  }
}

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
