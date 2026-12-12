const screenshotDialog = document.querySelector(".screenshot-dialog");

if (typeof screenshotDialog.showModal === "function") {
  const screenshotTitle = screenshotDialog.querySelector("#screenshot-title");
  const screenshotFrame = screenshotDialog.querySelector(".screenshot-frame");
  const screenshotZoom = screenshotDialog.querySelector("[data-screenshot-zoom]");
  const screenshotImage = document.createElement("img");
  let screenshotOpener;
  let pointerOnBackdrop = false;

  function setActualSize(actualSize) {
    screenshotFrame.classList.toggle("actual-size", actualSize);
    screenshotZoom.textContent = actualSize ? "Fit to window" : "Actual size";
    screenshotFrame.scrollTo(0, 0);
  }

  document.querySelectorAll("[data-screenshot]").forEach(link => {
    link.setAttribute("aria-haspopup", "dialog");
    link.addEventListener("click", event => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;

      event.preventDefault();
      screenshotOpener = link;
      screenshotTitle.textContent = link.dataset.screenshot;
      screenshotImage.alt = link.querySelector("img").alt;
      screenshotImage.src = link.href;
      screenshotFrame.replaceChildren(screenshotImage);
      setActualSize(false);
      screenshotDialog.showModal();
    });
  });

  screenshotZoom.addEventListener("click", () => {
    setActualSize(!screenshotFrame.classList.contains("actual-size"));
  });

  screenshotDialog.addEventListener("pointerdown", event => {
    pointerOnBackdrop = event.target === screenshotDialog;
  });

  screenshotDialog.addEventListener("click", event => {
    if (pointerOnBackdrop && event.target === screenshotDialog) screenshotDialog.close();
  });

  screenshotDialog.addEventListener("close", () => {
    pointerOnBackdrop = false;
    screenshotOpener.focus({preventScroll: true});
  });
}
