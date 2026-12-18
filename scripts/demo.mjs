// Copies the built library next to the browser demo and serves it.
// Usage: npm run demo
import { copyFileSync, readFileSync } from "node:fs";
import { createServer } from "node:http";

const folder = new URL("../examples/browser/", import.meta.url);
copyFileSync(new URL("../dist/index.js", import.meta.url), new URL("nsa-od.js", folder));

const types = { ".html": "text/html", ".js": "text/javascript" };
const port = Number(process.env.PORT) || 4173;
createServer((request, response) => {
  const path = request.url === "/" ? "index.html" : request.url.slice(1).split("?")[0];
  if (!/^[\w.-]+$/.test(path)) {
    response.writeHead(400).end();
    return;
  }
  try {
    const body = readFileSync(new URL(path, folder));
    const type = types[path.slice(path.lastIndexOf("."))] ?? "application/octet-stream";
    response.writeHead(200, { "content-type": `${type}; charset=utf-8` }).end(body);
  } catch {
    response.writeHead(404).end("Not found");
  }
}).listen(port, "127.0.0.1", () => {
  console.log(`Demo: http://localhost:${port}`);
});
