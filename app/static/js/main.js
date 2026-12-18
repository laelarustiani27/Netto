/* =========================================================
   NETTO — SCRIPT
   Daftar isi:
    1. Konfigurasi & helper
    2. Landing / global: scroll reveal, scroll effects, scroll spy
    3. Auth: toggle password
    4. App: perbandingan model (Prophet vs SARIMA)
    5. Init
   ========================================================= */

(function () {
  "use strict";

  document.documentElement.classList.add("js");

  /* =========================================================
     1. KONFIGURASI & HELPER
     ========================================================= */

  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var REVEAL_SELECTORS = [
    ".sec-head",
    ".code-window",
    ".services-grid > .service-card",
    ".about-visual",
    ".why-item",
    ".cta-banner .wrap > *",
    ".foot-grid > div",
  ];

  var PRESETS = {
    normal: { Diskon_Loyalty_Card_Promo: 443634, Diskon_Online: 4786, Refund: 22398, Jumlah_Transaksi: 375 },
    promo: { Diskon_Loyalty_Card_Promo: 750000, Diskon_Online: 12000, Refund: 15000, Jumlah_Transaksi: 600 },
    low: { Diskon_Loyalty_Card_Promo: 250000, Diskon_Online: 1500, Refund: 30000, Jumlah_Transaksi: 240 }
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function pad(n) {
    return (n < 10 ? "0" : "") + n;
  }

  function ready(fn) {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", fn);
    } else {
      fn();
    }
  }


  /* =========================================================
     2. LANDING / GLOBAL
     ========================================================= */

  /* ---------- Scroll reveal ---------- */

  function initReveal() {
    var targets = [];

    REVEAL_SELECTORS.forEach(function (selector) {
      document.querySelectorAll(selector).forEach(function (el, i) {
        el.setAttribute("data-reveal", "");
        el.style.setProperty("--reveal-delay", (i % 3) * 0.12 + "s");
        targets.push(el);
      });
    });

    if (reduceMotion || !("IntersectionObserver" in window)) {
      targets.forEach(function (el) { el.classList.add("is-revealed"); });
      return;
    }

    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-revealed");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });

    targets.forEach(function (el) { observer.observe(el); });
  }

  function initPageEntrance() {
    if (reduceMotion) return;

    var targets = document.querySelectorAll(
      ".vx-navbar, .vx-dashboard .vx-dashboard-banner, .vx-dashboard .vx-card"
    );

    Array.prototype.forEach.call(targets, function (el, index) {
      if (el.closest(".is-hidden")) return;

      el.style.setProperty("--page-enter-delay", Math.min(index, 5) * 0.11 + "s");
      el.classList.add("is-page-entering");
      el.addEventListener("animationend", function () {
        el.classList.remove("is-page-entering");
        el.style.removeProperty("--page-enter-delay");
      }, { once: true });
    });
  }

  /* ---------- Bar progres scroll & bayangan header ---------- */

  function initScrollEffects() {
    var progress = null;

    if (!reduceMotion) {
      progress = document.createElement("div");
      progress.className = "scroll-progress";
      progress.setAttribute("aria-hidden", "true");
      document.body.appendChild(progress);
    }

    var headers = document.querySelectorAll("header, .vx-navbar");
    var ticking = false;

    function update() {
      var doc = document.documentElement;
      var max = doc.scrollHeight - window.innerHeight;
      var y = window.scrollY || doc.scrollTop;

      if (progress) {
        progress.style.transform = "scaleX(" + (max > 0 ? Math.min(y / max, 1) : 0) + ")";
      }

      headers.forEach(function (el) {
        el.classList.toggle("is-scrolled", y > 8);
      });

      ticking = false;
    }

    window.addEventListener("scroll", function () {
      if (!ticking) {
        window.requestAnimationFrame(update);
        ticking = true;
      }
    }, { passive: true });

    window.addEventListener("resize", update);
    update();
  }

  /* ---------- Menu aktif saat scroll (scroll spy) ---------- */

  function initScrollSpy() {
    var links = document.querySelectorAll('.nav-links a[href^="#"]');
    if (!links.length || !("IntersectionObserver" in window)) return;

    var map = {};

    links.forEach(function (link) {
      var id = link.getAttribute("href").slice(1);
      if (id && byId(id)) map[id] = link;
    });

    var ids = Object.keys(map);
    if (!ids.length) return;

    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        links.forEach(function (l) { l.classList.remove("is-active"); });
        map[entry.target.id].classList.add("is-active");
      });
    }, { rootMargin: "-45% 0px -50% 0px", threshold: 0 });

    ids.forEach(function (id) { spy.observe(byId(id)); });
  }


  /* =========================================================
     3. AUTH — TOGGLE PASSWORD
     Delegasi event: berfungsi juga untuk tombol yang dimuat belakangan.
     ========================================================= */

  function initPasswordToggle() {
    document.addEventListener("click", function (e) {
      var btn = e.target.closest(".vx-toggle-pw");
      if (!btn) return;

      var field = byId(btn.getAttribute("data-target"));
      if (!field) return;

      var show = field.type === "password";
      field.type = show ? "text" : "password";
      btn.setAttribute("aria-pressed", String(show));

      var icon = btn.querySelector("i");
      if (icon) {
        icon.classList.toggle("bi-eye", !show);
        icon.classList.toggle("bi-eye-slash", show);
      }
    }, true);
  }


  /* =========================================================
     4. APP — PERBANDINGAN MODEL (Prophet vs SARIMA)
     ========================================================= */

  function initForecastDashboard() {
    var form = byId("forecastForm");
    if (!form || !window.Chart) return;

    var chart = null;
    var lastData = null;
    var submit = byId("btnRun");
    var status = byId("statusMsg");
    var alert = byId("errorAlert");

    function formatRupiah(value) {
      var number = Number(value);
      return "Rp " + (isFinite(number) ? number : 0).toLocaleString("id-ID", { maximumFractionDigits: 0 });
    }

    function byDate(rows, field) {
      var values = {};
      (rows || []).forEach(function (row) {
        values[row.ds] = Number(row[field]);
      });
      return values;
    }

    function dateList(data) {
      var dates = [];
      [data.history || [], data.prophet || [], data.sarima || []].forEach(function (rows) {
        rows.forEach(function (row) {
          if (dates.indexOf(row.ds) === -1) dates.push(row.ds);
        });
      });
      return dates;
    }

    function showError(message) {
      byId("errorMsg").textContent = message;
      alert.classList.remove("is-hidden");
    }

    function summary(rows) {
      var values = (rows || []).map(function (row) { return Number(row.yhat); })
        .filter(function (value) { return isFinite(value); });
      if (!values.length) return null;
      return {
        average: values.reduce(function (total, value) { return total + value; }, 0) / values.length,
        maximum: Math.max.apply(null, values)
      };
    }

    function renderTable(data, dates) {
      var prophet = byDate(data.prophet, "yhat");
      var sarima = byDate(data.sarima, "yhat");
      var prophetLower = byDate(data.prophet, "yhat_lower");
      var prophetUpper = byDate(data.prophet, "yhat_upper");
      var sarimaLower = byDate(data.sarima, "yhat_lower");
      var sarimaUpper = byDate(data.sarima, "yhat_upper");
      var body = byId("forecastTableBody");
      body.replaceChildren();

      function cell(row, value, className) {
        var td = row.insertCell();
        td.textContent = value;
        if (className) td.className = className;
      }

      function formatted(values, date) {
        return values[date] === undefined ? "—" : formatRupiah(values[date]);
      }

      dates.forEach(function (date) {
        if (date <= (data.history.length ? data.history[data.history.length - 1].ds : "")) return;
        var row = body.insertRow();
        cell(row, date);
        cell(row, formatted(prophet, date), "text-end vx-td-prophet");
        cell(row, formatted(prophetLower, date), "text-end");
        cell(row, formatted(prophetUpper, date), "text-end");
        cell(row, formatted(sarima, date), "text-end vx-td-sarima");
        cell(row, formatted(sarimaLower, date), "text-end");
        cell(row, formatted(sarimaUpper, date), "text-end");
      });
    }

    function renderForecast(data) {
      var history = data.history || [];
      var prophet = data.prophet || [];
      var sarima = data.sarima || [];
      if (!prophet.length && !sarima.length) {
        throw new Error([data.error_prophet, data.error_sarima].filter(Boolean).join("; ") || "Model tidak menghasilkan prediksi.");
      }

      var dates = dateList(data);
      var historyValues = byDate(history, "y");
      var prophetValues = byDate(prophet, "yhat");
      var sarimaValues = byDate(sarima, "yhat");
      var styles = getComputedStyle(document.documentElement);
      var colors = {
        history: styles.getPropertyValue("--pine").trim() || "#1b2a22",
        prophet: styles.getPropertyValue("--leaf").trim() || "#3f8f4f",
        sarima: styles.getPropertyValue("--stamp").trim() || "#c2410c"
      };

      byId("chartPlaceholder").classList.add("is-hidden");
      byId("chartWrapper").classList.remove("is-hidden");
      if (chart) chart.destroy();
      chart = new Chart(byId("forecastChart"), {
        type: "line",
        data: {
          labels: dates,
          datasets: [
            { label: "Aktual", data: dates.map(function (date) { return historyValues[date] ?? null; }), borderColor: colors.history, borderWidth: 1.5, pointRadius: 0, tension: 0.2 },
            { label: "Prophet", data: dates.map(function (date) { return prophetValues[date] ?? null; }), borderColor: colors.prophet, borderWidth: 2, pointRadius: 0, tension: 0.2 },
            { label: "SARIMA", data: dates.map(function (date) { return sarimaValues[date] ?? null; }), borderColor: colors.sarima, borderWidth: 2, pointRadius: 0, tension: 0.2 }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            legend: { position: "bottom" },
            tooltip: { callbacks: { label: function (context) { return context.dataset.label + ": " + formatRupiah(context.parsed.y); } } }
          },
          scales: {
            x: { grid: { display: false }, ticks: { maxTicksLimit: 8, maxRotation: 0 } },
            y: { ticks: { callback: function (value) { return formatRupiah(value); } } }
          }
        }
      });

      var prophetSummary = summary(prophet);
      var sarimaSummary = summary(sarima);
      if (prophetSummary) {
        byId("prophetAvg").textContent = formatRupiah(prophetSummary.average);
        byId("prophetMax").textContent = formatRupiah(prophetSummary.maximum);
      }
      if (sarimaSummary) {
        byId("sarimaAvg").textContent = formatRupiah(sarimaSummary.average);
        byId("sarimaMax").textContent = formatRupiah(sarimaSummary.maximum);
      }

      renderTable(data, dates);
      byId("metricCards").classList.remove("is-hidden");
      byId("tableCard").classList.remove("is-hidden");

      var warnings = [];
      if (data.error_prophet) warnings.push("Prophet: " + data.error_prophet);
      if (data.error_sarima) warnings.push("SARIMA: " + data.error_sarima);
      if (warnings.length) showError(warnings.join(" | "));
      status.textContent = "Forecast " + data.periods + " hari selesai.";
    }

    function downloadCsv() {
      if (!lastData) return;
      var dates = dateList(lastData).filter(function (date) {
        var end = lastData.history.length ? lastData.history[lastData.history.length - 1].ds : "";
        return date > end;
      });
      var fields = [
        ["Tanggal", null, null],
        ["Prophet", lastData.prophet, "yhat"],
        ["Prophet Lower", lastData.prophet, "yhat_lower"],
        ["Prophet Upper", lastData.prophet, "yhat_upper"],
        ["SARIMA", lastData.sarima, "yhat"],
        ["SARIMA Lower", lastData.sarima, "yhat_lower"],
        ["SARIMA Upper", lastData.sarima, "yhat_upper"]
      ];
      var maps = fields.map(function (field) { return field[1] ? byDate(field[1], field[2]) : null; });
      var rows = [fields.map(function (field) { return field[0]; })];
      dates.forEach(function (date) {
        rows.push([date].concat(maps.slice(1).map(function (map) { return map[date] ?? ""; })));
      });
      var csv = rows.map(function (row) {
        return row.map(function (value) { return '"' + String(value).replace(/"/g, '""') + '"'; }).join(",");
      }).join("\r\n");
      var link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" }));
      link.download = "forecast-" + lastData.periods + "-hari.csv";
      link.click();
      URL.revokeObjectURL(link.href);
    }

    form.addEventListener("submit", function (event) {
      event.preventDefault();
      alert.classList.add("is-hidden");
      status.textContent = "Forecast sedang dihitung. Mohon tunggu...";
      submit.disabled = true;
      submit.setAttribute("aria-busy", "true");
      submit.innerHTML =
        '<span class="spinner-border spinner-border-sm" aria-hidden="true"></span>' +
        '<span id="btnRunText">Sedang Menghitung Forecast...</span>';

      fetch(form.action, {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-Requested-With": "XMLHttpRequest" },
        body: new URLSearchParams(new FormData(form))
      })
        .then(function (response) {
          return response.json().then(function (data) {
            if (!response.ok) throw new Error(data.message || "Forecast gagal dijalankan.");
            return data;
          });
        })
        .then(function (data) {
          if (data.status !== "success") throw new Error(data.message || "Forecast gagal dijalankan.");
          lastData = data;
          renderForecast(data);
        })
        .catch(function (error) {
          showError(error.message || "Terjadi kesalahan saat menjalankan forecast.");
          status.textContent = "Forecast gagal.";
        })
        .then(function () {
          submit.disabled = false;
          submit.setAttribute("aria-busy", "false");
          submit.innerHTML =
            '<i class="bi bi-play-fill" aria-hidden="true"></i>' +
            '<span id="btnRunText">Jalankan Forecast</span>';
        });
    });

    var exportButton = byId("btnExportCSV");
    if (exportButton) exportButton.addEventListener("click", downloadCsv);
  }

  function initAnalysisCharts() {
    var dataElement = byId("analysis-chart-data");
    if (!dataElement || !window.Chart) return;

    var data = JSON.parse(dataElement.textContent);
    var styles = getComputedStyle(document.documentElement);
    var colors = {
      text: styles.getPropertyValue("--ink-soft").trim(),
      primary: styles.getPropertyValue("--stamp").trim(),
      secondary: styles.getPropertyValue("--leaf").trim()
    };
    Chart.defaults.color = colors.text;

    function renderCorrelationChart(id, label, values) {
      var bound = data.confidence_interval;
      new Chart(byId(id), {
        type: "bar",
        data: {
          labels: data.lags,
          datasets: [
            { label: label, data: values, backgroundColor: colors.primary, borderColor: colors.primary },
            { type: "line", data: data.lags.map(function () { return bound; }), borderColor: colors.secondary, borderDash: [5, 5], pointRadius: 0, borderWidth: 1 },
            { type: "line", data: data.lags.map(function () { return -bound; }), borderColor: colors.secondary, borderDash: [5, 5], pointRadius: 0, borderWidth: 1 }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: { y: { beginAtZero: false } }
        }
      });
    }

    renderCorrelationChart("acfChart", "ACF", data.acf);
    renderCorrelationChart("pacfChart", "PACF", data.pacf);
    new Chart(byId("weeklyChart"), {
      type: "bar",
      data: {
        labels: data.weekdays,
        datasets: [{
          label: "Rata-rata penjualan bersih",
          data: data.weekly_sales,
          backgroundColor: colors.secondary
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } }
      }
    });
  }

  /* ---------- Helper input ---------- */

  function getRange(id) {
    return document.querySelector('[data-sync="' + id + '"]');
  }

  function syncRange(id) {
    var input = byId(id);
    var range = getRange(id);
    if (input && range) range.value = input.value;
  }

  function updateDelta(id) {
    var input = byId(id);
    var chip = document.querySelector('[data-delta-for="' + id + '"]');
    if (!input || !chip) return;

    var avg = parseFloat(input.dataset.avg);
    var val = parseFloat(input.value);

    if (!avg || isNaN(val)) {
      chip.textContent = "";
      chip.className = "vx-tm-delta";
      return;
    }

    var pct = Math.round(((val - avg) / avg) * 100);
    chip.textContent = (pct > 0 ? "+" : "") + pct + "% vs rata-rata";
    chip.className = "vx-tm-delta " + (pct > 0 ? "is-up" : pct < 0 ? "is-down" : "");
  }

  function setValue(id, value) {
    var input = byId(id);
    if (!input) return;

    input.value = value;
    syncRange(id);
    updateDelta(id);
  }

  /* ---------- Form skenario ---------- */

  function initTestModel() {
    var form = byId("scenarioForm");
    if (!form) return;

    var fieldIds = Object.keys(PRESETS.normal);
    var presetButtons = document.querySelectorAll("[data-preset]");

    function clearActivePreset() {
      presetButtons.forEach(function (b) { b.classList.remove("is-active"); });
    }

    // Input angka <-> slider, plus chip selisih terhadap rata-rata
    fieldIds.forEach(function (id) {
      var input = byId(id);
      var range = getRange(id);
      if (!input) return;

      syncRange(id);
      updateDelta(id);

      input.addEventListener("input", function () {
        syncRange(id);
        updateDelta(id);
        clearActivePreset();
      });

      if (range) {
        range.addEventListener("input", function () {
          input.value = range.value;
          updateDelta(id);
          clearActivePreset();
        });
      }
    });

    // Preset (Normal / Promo / Rendah)
    presetButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var preset = PRESETS[btn.dataset.preset];
        if (!preset) return;

        fieldIds.forEach(function (id) { setValue(id, preset[id]); });
        clearActivePreset();
        btn.classList.add("is-active");
      });
    });

    // Tombol cepat tanggal (+N hari dari tanggal minimum)
    var dateInput = byId("target_date");

    document.querySelectorAll("[data-add-days]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (!dateInput || !dateInput.min) return;

        var parts = dateInput.min.split("-");
        var d = new Date(+parts[0], +parts[1] - 1, +parts[2]);
        d.setDate(d.getDate() + parseInt(btn.dataset.addDays, 10) - 1);

        dateInput.value = d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate());
      });
    });

    // Tombol submit: tampilkan spinner
    form.addEventListener("submit", function () {
      var submit = byId("btnSubmit");
      if (!submit) return;

      submit.disabled = true;
      submit.setAttribute("aria-busy", "true");
      submit.innerHTML =
        '<span class="spinner-border spinner-border-sm" aria-hidden="true"></span>' +
        "<span>Sedang menghitung prediksi skenario...</span>";
    });

    // Bar hasil model (lebar relatif terhadap nilai terbesar)
    var barItems = document.querySelectorAll("[data-bar-value]");

    if (barItems.length) {
      var max = 0;

      barItems.forEach(function (b) {
        max = Math.max(max, parseFloat(b.dataset.barValue) || 0);
      });

      window.requestAnimationFrame(function () {
        barItems.forEach(function (b) {
          var fill = b.querySelector(".vx-tm-bar-fill");
          var v = parseFloat(b.dataset.barValue) || 0;
          if (fill && max > 0) fill.style.width = Math.max((v / max) * 100, 4) + "%";
        });
      });
    }

    // Di layar kecil, gulir otomatis ke kartu hasil
    var resultCard = byId("resultCard");

    if (resultCard && window.innerWidth < 992) {
      resultCard.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    }
  }


  /* =========================================================
     5. INIT
     ========================================================= */

  initPasswordToggle();

  ready(function () {
    initPageEntrance();
    initReveal();
    initScrollEffects();
    initScrollSpy();
    initForecastDashboard();
    initAnalysisCharts();
    initTestModel();
  });

})();