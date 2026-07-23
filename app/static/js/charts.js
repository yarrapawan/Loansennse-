/**
 * LoanSense Charts Module
 * All Chart.js chart initializations for the Analytics Dashboard.
 */

const COLORS = {
  primary:  '#4361ee',
  accent:   '#7209b7',
  pink:     '#f72585',
  cyan:     '#4cc9f0',
  green:    '#22c55e',
  orange:   '#f59e0b',
  red:      '#ef4444',
};

const PALETTE = [COLORS.primary, COLORS.accent, COLORS.pink, COLORS.cyan, COLORS.green];

Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.color = getComputedStyle(document.documentElement).getPropertyValue('--text-muted').trim() || '#64748b';

/**
 * Initialize all dashboard charts.
 * Called from dashboard.html on DOMContentLoaded.
 */
async function initDashboardCharts() {
  // Fetch metrics from API for model comparison charts
  let models = [];
  try {
    const token = getToken ? getToken() : localStorage.getItem('ls_token');
    const res = await fetch('/api/metrics', {
      headers: token ? { 'Authorization': `Bearer ${token}` } : {}
    });
    if (res.ok) {
      const data = await res.json();
      models = data.models || [];
    }
  } catch (e) {
    console.warn('Could not load metrics:', e);
  }

  renderClassDistChart();
  renderIncomeChart();
  renderSmoteChart();

  if (models.length > 0) {
    renderRadarChart(models);
    renderBizCostChart(models);
    renderGroupedBarChart(models);
  }

  renderRiskDonut();
  renderTrendLine();
}

/* ── Dataset Overview Charts ── */

function renderClassDistChart() {
  const ctx = document.getElementById('classDistChart');
  if (!ctx) return;
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Approved (Y)', 'Rejected (N)'],
      datasets: [{
        label: 'Count',
        data: [424, 190],
        backgroundColor: [COLORS.green + 'cc', COLORS.red + 'cc'],
        borderColor: [COLORS.green, COLORS.red],
        borderWidth: 2,
        borderRadius: 8,
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false }, title: { display: false } },
      scales: { y: { beginAtZero: true, grid: { color: 'rgba(100,116,139,0.1)' } }, x: { grid: { display: false } } }
    }
  });
}

function renderIncomeChart() {
  const ctx = document.getElementById('incomeChart');
  if (!ctx) return;
  const labels = ['<2K', '2K-4K', '4K-6K', '6K-8K', '8K-10K', '>10K'];
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'Approved', data: [30, 95, 120, 85, 60, 34], backgroundColor: COLORS.green + 'bb', borderRadius: 6 },
        { label: 'Rejected', data: [25, 45, 50, 35, 20, 15], backgroundColor: COLORS.red + 'bb', borderRadius: 6 },
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { position: 'top' } },
      scales: { x: { stacked: false, grid: { display: false } }, y: { beginAtZero: true, grid: { color: 'rgba(100,116,139,0.1)' } } }
    }
  });
}

function renderSmoteChart() {
  const ctx = document.getElementById('smoteChart');
  if (!ctx) return;
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Before SMOTE', 'After SMOTE'],
      datasets: [
        { label: 'Approved', data: [339, 339], backgroundColor: COLORS.green + 'bb', borderRadius: 6 },
        { label: 'Rejected', data: [152, 339], backgroundColor: COLORS.red + 'bb', borderRadius: 6 },
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: 'top' },
        title: { display: true, text: 'Class Balance: Before vs After SMOTE', font: { size: 12 } }
      },
      scales: { x: { grid: { display: false } }, y: { beginAtZero: true, grid: { color: 'rgba(100,116,139,0.1)' } } }
    }
  });
}

/* ── Model Comparison Charts ── */

function renderRadarChart(models) {
  const ctx = document.getElementById('radarChart2');
  if (!ctx) return;
  new Chart(ctx, {
    type: 'radar',
    data: {
      labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'F1-Rejection', 'ROC-AUC'],
      datasets: models.map((m, i) => ({
        label: m.model_name,
        data: [m.accuracy, m.precision, m.recall, m.f1_score, m.f1_rejection, m.roc_auc].map(v => +(v * 100).toFixed(1)),
        borderColor: PALETTE[i % PALETTE.length],
        backgroundColor: PALETTE[i % PALETTE.length] + '22',
        borderWidth: 2,
        pointRadius: 4,
        pointBackgroundColor: PALETTE[i % PALETTE.length],
      }))
    },
    options: {
      responsive: true,
      scales: {
        r: {
          min: 0, max: 100,
          ticks: { stepSize: 20, backdropColor: 'transparent' },
          grid: { color: 'rgba(100,116,139,0.2)' },
          angleLines: { color: 'rgba(100,116,139,0.2)' }
        }
      },
      plugins: { legend: { position: 'bottom' } }
    }
  });
}

function renderBizCostChart(models) {
  const ctx = document.getElementById('bizCostChart');
  if (!ctx) return;
  const sorted = [...models].sort((a, b) => a.business_cost - b.business_cost);
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map(m => m.model_name),
      datasets: [{
        label: 'Business Cost (lower = better)',
        data: sorted.map(m => m.business_cost),
        backgroundColor: sorted.map((_, i) => i === 0 ? COLORS.green + 'cc' : COLORS.orange + 'cc'),
        borderColor: sorted.map((_, i) => i === 0 ? COLORS.green : COLORS.orange),
        borderWidth: 2,
        borderRadius: 8,
      }]
    },
    options: {
      responsive: true,
      indexAxis: 'y',
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: ctx => ` Cost: ${ctx.raw}` } } },
      scales: { x: { beginAtZero: true, grid: { color: 'rgba(100,116,139,0.1)' } }, y: { grid: { display: false } } }
    }
  });
}

function renderGroupedBarChart(models) {
  const ctx = document.getElementById('groupedBar');
  if (!ctx) return;
  const metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'];
  const metricLabels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'];
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: metricLabels,
      datasets: models.map((m, i) => ({
        label: m.model_name,
        data: metrics.map(k => +(m[k] * 100).toFixed(1)),
        backgroundColor: PALETTE[i % PALETTE.length] + 'bb',
        borderColor: PALETTE[i % PALETTE.length],
        borderWidth: 1,
        borderRadius: 4,
      }))
    },
    options: {
      responsive: true,
      plugins: { legend: { position: 'bottom' } },
      scales: {
        y: { beginAtZero: true, max: 100, grid: { color: 'rgba(100,116,139,0.1)' }, ticks: { callback: v => v + '%' } },
        x: { grid: { display: false } }
      }
    }
  });
}

/* ── Prediction Analytics Charts ── */

function renderRiskDonut() {
  const ctx = document.getElementById('riskDonut');
  if (!ctx) return;
  new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Low Risk', 'Medium Risk', 'High Risk'],
      datasets: [{
        data: [45, 30, 25],
        backgroundColor: [COLORS.green + 'cc', COLORS.orange + 'cc', COLORS.red + 'cc'],
        borderColor: [COLORS.green, COLORS.orange, COLORS.red],
        borderWidth: 2,
        hoverOffset: 8,
      }]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: 'bottom' },
        tooltip: { callbacks: { label: ctx => ` ${ctx.label}: ${ctx.raw}%` } }
      },
      cutout: '65%',
    }
  });
}

function renderTrendLine() {
  const ctx = document.getElementById('trendLine');
  if (!ctx) return;
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'];
  new Chart(ctx, {
    type: 'line',
    data: {
      labels: months,
      datasets: [
        {
          label: 'Approved',
          data: [12, 19, 15, 28, 22, 35],
          borderColor: COLORS.green,
          backgroundColor: COLORS.green + '22',
          fill: true,
          tension: 0.4,
          pointRadius: 5,
          pointBackgroundColor: COLORS.green,
        },
        {
          label: 'Rejected',
          data: [5, 8, 7, 11, 9, 14],
          borderColor: COLORS.red,
          backgroundColor: COLORS.red + '22',
          fill: true,
          tension: 0.4,
          pointRadius: 5,
          pointBackgroundColor: COLORS.red,
        }
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { position: 'top' } },
      scales: {
        y: { beginAtZero: true, grid: { color: 'rgba(100,116,139,0.1)' } },
        x: { grid: { display: false } }
      }
    }
  });
}
