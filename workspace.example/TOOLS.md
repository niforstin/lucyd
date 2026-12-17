# Tools

Placeholder. The daemon generates this file, so nothing written here lasts.

At every startup, right after the tools are registered, and after every
skills rescan (SIGUSR1, a `load_skill` miss), `LucydDaemon._write_tools_md`
(`lucyd.py`) builds a catalog of the registered tools and of the skills
`load_skill` offers. The tools are every name in `[tools] enabled` that
registered, built-in or from a `plugins.d/` plugin, talker-gated ones such as
`send_message` included. It writes
`<workspace>/TOOLS.md` only when that catalog differs from the file on disk,
and logs `Generated TOOLS.md (N tools, M skills)`; otherwise it logs
`TOOLS.md unchanged (N tools, M skills)`. The first start replaces this text,
and any later restart replaces a hand edit.

What it writes: tools in registration order, each with its full description,
then skills sorted by name: every skill in the workspace skills directory
except the `[agent.skills] always_on` ones, which are in the system prompt
already. The `# Skills` part appears only when `load_skill` is registered and
at least one such skill exists.

```markdown
# Tools

- **read**: <the tool's description>
- **write**: <the tool's description>
...

# Skills

Load with `load_skill(name="...")` when you need specialized instructions.

- **example-skill**: Demonstrates the skill file format
```

The model does not need this file. The tools offered in a turn reach it as
tool schemas, and the skill index is injected into the system prompt's
semi-stable tier. `[agent.context]` loads no file by default, and
`lucyd.toml.example` deliberately leaves TOOLS.md out of `stable`: listing it
would repeat the same text in every system prompt.

The agent's `write` and `edit` tools refuse `TOOLS.md` at the workspace root.
When a restart or a rescan changes the catalog (a tool or skill added, removed
or re-described), the next maintenance pass (with `[maintain] enabled`) counts
the file as changed, and its brief carries the diff against the copy the
previous pass saw.
