// VS Code / Cursor Companion Extension for LLR Tier-2 CorpusSuffixIndex
"use strict";

const vscode = require("vscode");
const http = require("http");
const https = require("https");

function postCorpus(serverUrl, payload) {
  return new Promise((resolve, reject) => {
    const url = new URL("/v1/llr/corpus", serverUrl);
    const body = Buffer.from(JSON.stringify(payload), "utf8");
    const mod = url.protocol === "https:" ? https : http;
    const req = mod.request(
      url,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": body.length,
        },
        timeout: 3000,
      },
      (res) => {
        res.resume();
        resolve(res.statusCode || 0);
      }
    );
    req.on("error", reject);
    req.on("timeout", () => req.destroy(new Error("timeout")));
    req.write(body);
    req.end();
  });
}

async function syncDocument(doc, statusBar) {
  const cfg = vscode.workspace.getConfiguration("llr");
  const serverUrl = cfg.get("serverUrl", "http://127.0.0.1:8000");
  const maxBytes = cfg.get("maxFileBytes", 131072);
  if (!doc || doc.isUntitled || doc.uri.scheme !== "file") return;
  const text = doc.getText();
  if (Buffer.byteLength(text, "utf8") > maxBytes) return;
  try {
    await postCorpus(serverUrl, {
      files: [{ path: doc.uri.fsPath, language: doc.languageId, content: text }],
    });
    statusBar.text = "$(zap) LLR Tier-2 Synced";
  } catch (_err) {
    statusBar.text = "$(plug) LLR Server Offline";
  }
}

function activate(context) {
  const statusBar = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBar.text = "$(zap) LLR Ready";
  statusBar.command = "llr.syncWorkspaceCorpus";
  statusBar.show();

  const cmd = vscode.commands.registerCommand("llr.syncWorkspaceCorpus", async () => {
    const docs = vscode.workspace.textDocuments.filter((d) => d.uri.scheme === "file");
    for (const d of docs) {
      await syncDocument(d, statusBar);
    }
    vscode.window.showInformationMessage(`LLR synced ${docs.length} open file(s) to Tier-2 CorpusSuffixIndex.`);
  });

  const onSave = vscode.workspace.onDidSaveTextDocument(async (doc) => {
    const cfg = vscode.workspace.getConfiguration("llr");
    if (cfg.get("autoSyncOnSave", true)) {
      await syncDocument(doc, statusBar);
    }
  });

  context.subscriptions.push(statusBar, cmd, onSave);
}

function deactivate() {}

module.exports = { activate, deactivate };
