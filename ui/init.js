(function () {
  var narrow = window.matchMedia && window.matchMedia("(max-width: 860px)").matches;
  var saved = null;
  try {
    saved = localStorage.getItem("maya_rail");
  } catch (_) {}
  var mode = narrow ? "closed" : saved === "closed" ? "closed" : "open";
  document.documentElement.setAttribute("data-rail", mode);
})();
