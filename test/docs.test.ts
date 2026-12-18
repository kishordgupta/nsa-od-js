/**
 * Runs the examples in the documentation.
 *
 * In README.md and docs/*.md, every ```js block is run, in order, and what
 * it prints must equal the ```text block that follows it. Blocks in other
 * languages (```ts, ```bash) are not run.
 */
import { readFileSync, readdirSync } from "node:fs";
import { expect, test } from "vitest";
import * as nsa from "../src/index.js";

const root = new URL("../", import.meta.url);
const files = [
  "README.md",
  ...readdirSync(new URL("docs/", root))
    .filter((file) => file.endsWith(".md"))
    .map((file) => `docs/${file}`),
];

test.each(files)("examples in %s", (file) => {
  const text = readFileSync(new URL(file, root), "utf8").replaceAll("\r\n", "\n");
  const blocks = [...text.matchAll(/```(\w+)\n([\s\S]*?)```/g)].map((match) => ({
    language: match[1]!,
    body: match[2]!,
  }));
  let code = "";
  let expected = "";
  blocks.forEach((block, i) => {
    if (block.language !== "js") return;
    code += block.body.replace(/^import \{[^}]*\} from "nsa-od";\n/gm, "") + "\n";
    if (blocks[i + 1]?.language === "text") expected += blocks[i + 1]!.body;
  });
  // These pages have examples; an empty result would mean none was found.
  if (file === "README.md" || file === "docs/thresholds.md") expect(code).not.toBe("");
  if (code === "") return;
  expect(code).not.toMatch(/^import /m);
  const printed: string[] = [];
  const console = { log: (...values: unknown[]) => printed.push(values.join(" ")) };
  new Function("console", ...Object.keys(nsa), code)(console, ...Object.values(nsa));
  expect(printed.join("\n") + "\n").toBe(expected);
});
