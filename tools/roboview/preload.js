const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('roboview', {
  isElectron: true,
  pickEpisodesDir: () => ipcRenderer.invoke('roboview:pick-episodes-dir'),
});
