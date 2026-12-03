// Service worker: adds "Convert image to LaTeX" to the right-click menu of
// images and opens the extension window on that image.

const MENU_ID = "image-to-latex";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: MENU_ID,
    title: "Convert image to LaTeX",
    contexts: ["image"],
  });
});

chrome.contextMenus.onClicked.addListener((info) => {
  if (info.menuItemId !== MENU_ID || !info.srcUrl) return;
  const url = chrome.runtime.getURL("popup.html") + "?src=" + encodeURIComponent(info.srcUrl);
  chrome.windows.create({ url, type: "popup", width: 400, height: 660 });
});
