"use strict";
(() => {
  const get = (key) => document.getElementById(key);
  const query = get("query");
  const url = new URL(location.href);
  const sections = Array.from(
    document.querySelectorAll("#words section"),
    (section) => ({
      section,
      link: document.querySelector('aside a[href="#' + section.id + '"]'),
      rows: Array.from(section.querySelectorAll("dl > div"), (row) => ({
        row,
        words: (
          row.firstElementChild.textContent +
          " " +
          row.lastElementChild.textContent +
          " " +
          section.querySelector("h2").textContent
        )
          .toLowerCase()
          .split(/[^a-z0-9]+/),
      })),
    }),
  );
  function find() {
    const terms = query.value
      .trim()
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .filter(Boolean);
    let count = 0;
    for (const { section, link, rows } of sections) {
      let matches = 0;
      for (const { row, words } of rows) {
        row.hidden = !terms.every((q) =>
          words.some((word) =>
            q.length <= 2 ? word === q : word.startsWith(q),
          ),
        );
        if (!row.hidden) matches++;
      }
      section.hidden = link.hidden = !matches;
      count += matches;
    }
    get("matches").textContent = count
      ? count + (count === 1 ? " definition" : " definitions")
      : "No matches. Try a shorter word or clear the search.";
    get("reset").hidden = !query.value;
    if (url.protocol !== "file:") {
      if (query.value.trim()) url.searchParams.set("q", query.value.trim());
      else url.searchParams.delete("q");
      url.hash =
        location.hash &&
        !document.getElementById(location.hash.slice(1))?.hidden
          ? location.hash
          : "";
      history.replaceState(null, "", url);
    }
  }
  query.value = url.searchParams.get("q") || "";
  query.oninput = find;
  get("reset").onclick = () => {
    query.value = "";
    find();
    query.focus();
  };
  get("find").hidden = false;
  find();
})();
