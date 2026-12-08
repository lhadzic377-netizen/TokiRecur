document.addEventListener("DOMContentLoaded", () => {
  const menu = document.querySelector(".docs-menu");
  if (menu) {
    const isOpen = () => menu.getAttribute("aria-expanded") === "true";
    const setOpen = (open) => menu.setAttribute("aria-expanded", String(open));
    setOpen(false);
    menu.hidden = false;
    menu.addEventListener("click", () => setOpen(!isOpen()));
    menu.closest("nav").addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || !isOpen() || !menu.getClientRects().length) return;
      setOpen(false);
      menu.focus();
    });
  }

  document.querySelectorAll("pre").forEach((pre) => {
    const code = pre.querySelector("code");
    if (!code) return;

    const btn = document.createElement("button");
    btn.className = "copy";
    btn.type = "button";
    btn.textContent = "Copy";
    btn.setAttribute("aria-label", "Copy code to clipboard");

    const status = document.createElement("span");
    status.className = "copy-status";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");

    let timer;
    const reset = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        btn.textContent = "Copy";
        btn.classList.remove("done");
        status.textContent = "";
      }, 1600);
    };

    btn.addEventListener("click", async () => {
      try {
        if (!navigator.clipboard) throw new Error("clipboard unavailable");
        await navigator.clipboard.writeText(code.textContent);
        btn.textContent = "Copied";
        btn.classList.add("done");
        status.textContent = "Copied to clipboard";
        reset();
      } catch {
        btn.textContent = "Copy failed";
        btn.classList.remove("done");
        status.textContent = "Select the code and copy it manually";
        reset();
      }
    });

    const block = document.createElement("div");
    block.className = "code-block";
    const tools = document.createElement("div");
    tools.className = "code-tools";
    pre.before(block);
    block.append(tools, pre);
    tools.append(status, btn);
  });

  document.documentElement.dataset.siteReady = "1";
});
