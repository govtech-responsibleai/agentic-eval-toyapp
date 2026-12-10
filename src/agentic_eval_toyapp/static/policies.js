(function () {
  "use strict";

  // Opens the policy section that holds the element named by the URL hash,
  // then brings the element into view. Unknown or empty hashes are ignored.
  function revealHashTarget() {
    var rawId = window.location.hash.slice(1);
    if (!rawId) {
      return;
    }
    var id;
    try {
      id = decodeURIComponent(rawId);
    } catch (error) {
      return;
    }
    var target = document.getElementById(id);
    if (!target) {
      return;
    }
    var details = target.closest("details");
    if (details) {
      details.open = true;
    }
    target.scrollIntoView();
    if (target.tabIndex === -1 && target.hasAttribute("tabindex")) {
      target.focus({ preventScroll: true });
    }
  }

  window.addEventListener("hashchange", revealHashTarget);
  revealHashTarget();
})();
