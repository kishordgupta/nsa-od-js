// Serves the browser demo with the local build of the library in place of
// the published package that the page normally loads from npm.
// Usage: npm run demo
import { copyFileSync, readFileSync } from "node:fs";
import { createServer } from "node:http";

const folder = new URL("../examples/browser/", import.meta.url);
copyFileSync(new URL("../dist/index.js", import.meta.url), new URL("nsa-od.js", folder));

const types = { ".html": "text/html", ".js": "text/javascript", ".csv": "text/csv" };
const port = Number(process.env.PORT) || 4173;
createServer((request, response) => {
  const path = request.url === "/" ? "index.html" : request.url.slice(1).split("?")[0];
  if (!/^[\w.-]+$/.test(path)) {
    response.writeHead(400).end();
    return;
  }
  try {
    let body = readFileSync(new URL(path, folder));
    // The page loads the library from npm; here it gets the local build.
    if (path === "index.html") {
      body = body.toString().replace(/"https:\/\/unpkg\.com\/nsa-od[^"]*"/, '"./nsa-od.js"');
    }
    const type = types[path.slice(path.lastIndexOf("."))] ?? "application/octet-stream";
    response.writeHead(200, { "content-type": `${type}; charset=utf-8` }).end(body);
  } catch {
    response.writeHead(404).end("Not found");
  }
}).listen(port, "127.0.0.1", () => {
  console.log(`Demo: http://localhost:${port}`);
});
