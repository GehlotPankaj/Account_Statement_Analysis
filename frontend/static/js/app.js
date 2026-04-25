/**
 * Account Statement Analysis — Frontend Application
 * Handles API calls, charts, and UI interactions.
 */

const API_BASE = '/api/v1';

// Use a fixed demo user ID so uploaded statements show on the dashboard
const USER_ID = 'demo-user';

// ═══════════════════════════════════════════════════════
// Navigation
// ═══════════════════════════════════════════════════════

const navItems = document.querySelectorAll('.nav-item');
const sections = document.querySelectorAll('.content-section');
const pageTitle = document.getElementById('pageTitle');
const pageSubtitle = document.getElementById('pageSubtitle');

const sectionMeta = {
    dashboard: { title: 'Dashboard', subtitle: 'Financial overview and insights' },
    upload: { title: 'Upload', subtitle: 'Upload bank statements for analysis' },
    transactions: { title: 'Transactions', subtitle: 'Browse and filter all transactions' },
    analytics: { title: 'Analytics', subtitle: 'Spending patterns and breakdowns' },
    anomalies: { title: 'Anomalies', subtitle: 'Flagged suspicious transactions' },
    predictions: { title: 'Predictions', subtitle: 'Spending forecasts and budgets' },
};

navItems.forEach(item => {
    item.addEventListener('click', e => {
        e.preventDefault();
        const sectionId = item.dataset.section;
        switchSection(sectionId);
    });
});

function switchSection(id) {
    navItems.forEach(n => n.classList.remove('active'));
    sections.forEach(s => s.classList.remove('active'));

    document.querySelector(`[data-section="${id}"]`)?.classList.add('active');
    document.getElementById(`section-${id}`)?.classList.add('active');

    const meta = sectionMeta[id] || {};
    pageTitle.textContent = meta.title || id;
    pageSubtitle.textContent = meta.subtitle || '';

    // Load section data
    if (id === 'dashboard') loadDashboard();
    if (id === 'transactions') loadTransactions();
    if (id === 'analytics') loadAnalytics();
    if (id === 'anomalies') loadAnomalies();
    if (id === 'predictions') loadPredictions();
    if (id === 'upload') loadStatements();

    // Close sidebar on mobile
    document.getElementById('sidebar').classList.remove('open');
}

// Mobile menu toggle
document.getElementById('menuToggle')?.addEventListener('click', () => {
    document.getElementById('sidebar').classList.toggle('open');
});

// ═══════════════════════════════════════════════════════
// API Helpers
// ═══════════════════════════════════════════════════════

async function api(path, options = {}) {
    try {
        const res = await fetch(`${API_BASE}${path}`, {
            headers: { 'Content-Type': 'application/json', ...options.headers },
            ...options,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return await res.json();
    } catch (err) {
        console.error(`API Error [${path}]:`, err);
        return null;
    }
}

function formatCurrency(val) {
    return new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        minimumFractionDigits: 2,
    }).format(val || 0);
}

function formatDate(d) {
    if (!d) return '-';
    return new Date(d).toLocaleDateString('en-US', {
        year: 'numeric', month: 'short', day: 'numeric',
    });
}

// ═══════════════════════════════════════════════════════
// Color palette for charts
// ═══════════════════════════════════════════════════════
const CHART_COLORS = [
    '#8b5cf6', '#3b82f6', '#10b981', '#f59e0b', '#ef4444',
    '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1',
    '#14b8a6', '#a855f7', '#eab308', '#64748b', '#dc2626',
    '#0ea5e9', '#d946ef', '#22c55e',
];

const chartDefaults = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            labels: { color: '#8b8fa3', font: { family: 'Inter', size: 12 } },
        },
    },
    scales: {
        x: { ticks: { color: '#5c5f73', font: { family: 'Inter', size: 11 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: '#5c5f73', font: { family: 'Inter', size: 11 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
    },
};

let chartInstances = {};

function destroyChart(id) {
    if (chartInstances[id]) {
        chartInstances[id].destroy();
        delete chartInstances[id];
    }
}

// ═══════════════════════════════════════════════════════
// Dashboard
// ═══════════════════════════════════════════════════════

async function loadDashboard() {
    const [spending, txnData, anomalyData] = await Promise.all([
        api(`/analytics/spending?user_id=${USER_ID}&period=monthly`),
        api(`/transactions?user_id=${USER_ID}&limit=10`),
        api(`/analytics/anomalies?user_id=${USER_ID}`),
    ]);

    // Stats
    if (spending) {
        document.getElementById('statTotalSpent').textContent = formatCurrency(spending.total_spent);
        document.getElementById('statTotalIncome').textContent = formatCurrency(spending.total_income);
        document.getElementById('statNetSavings').textContent = formatCurrency(spending.net_savings);
    }
    if (anomalyData) {
        document.getElementById('statAnomalies').textContent = anomalyData.anomaly_count || 0;
    }

    // Category chart (Doughnut)
    if (spending?.breakdown?.length) {
        destroyChart('categoryChart');
        const ctx = document.getElementById('categoryChart').getContext('2d');
        chartInstances['categoryChart'] = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: spending.breakdown.map(b => b.category),
                datasets: [{
                    data: spending.breakdown.map(b => b.total_amount),
                    backgroundColor: CHART_COLORS.slice(0, spending.breakdown.length),
                    borderWidth: 0,
                    hoverOffset: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '65%',
                plugins: {
                    legend: {
                        position: 'right',
                        labels: { color: '#8b8fa3', font: { family: 'Inter', size: 11 }, padding: 12 },
                    },
                },
            },
        });
    }

    // Trend chart (Line)
    if (spending?.trend?.length) {
        destroyChart('trendChart');
        const ctx = document.getElementById('trendChart').getContext('2d');
        chartInstances['trendChart'] = new Chart(ctx, {
            type: 'line',
            data: {
                labels: spending.trend.map(t => t.period),
                datasets: [{
                    label: 'Spending',
                    data: spending.trend.map(t => t.amount),
                    borderColor: '#8b5cf6',
                    backgroundColor: 'rgba(139, 92, 246, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointBackgroundColor: '#8b5cf6',
                    pointRadius: 4,
                    pointHoverRadius: 6,
                }],
            },
            options: {
                ...chartDefaults,
                plugins: { legend: { display: false } },
            },
        });
    }

    // Recent transactions table
    const tbody = document.getElementById('recentTransactionsBody');
    if (txnData?.transactions?.length) {
        tbody.innerHTML = txnData.transactions.map(t => `
            <tr>
                <td>${formatDate(t.transaction_date)}</td>
                <td>${t.description || '-'}</td>
                <td><span class="badge badge-category">${t.category || 'N/A'}</span></td>
                <td style="font-weight:600">${formatCurrency(t.amount)}</td>
                <td><span class="badge badge-${t.transaction_type}">${t.transaction_type}</span></td>
                <td>${t.is_anomaly ? '<span class="badge badge-anomaly">⚠ Anomaly</span>' : '<span class="badge badge-normal">Normal</span>'}</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="6" class="empty-state">No transactions found. Upload a statement to get started.</td></tr>';
    }
}

// ═══════════════════════════════════════════════════════
// Upload
// ═══════════════════════════════════════════════════════

const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const progressDiv = document.getElementById('uploadProgress');
const progressBar = document.getElementById('progressFill');
const statusText = document.getElementById('uploadStatus');

browseBtn?.addEventListener('click', e => { e.stopPropagation(); fileInput.click(); });
uploadZone?.addEventListener('click', () => fileInput.click());

// Drag & drop
uploadZone?.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone?.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone?.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
});

fileInput?.addEventListener('change', () => {
    if (fileInput.files.length) uploadFile(fileInput.files[0]);
});

async function uploadFile(file) {
    const maxSize = 10 * 1024 * 1024; // 10MB
    if (file.size > maxSize) {
        alert('File too large. Maximum size is 10MB.');
        return;
    }

    uploadZone.style.display = 'none';
    progressDiv.style.display = 'block';
    progressBar.style.width = '0%';
    statusText.textContent = `Uploading ${file.name}...`;

    const formData = new FormData();
    formData.append('file', file);
    formData.append('user_id', USER_ID);

    try {
        // Simulate progress
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress = Math.min(progress + Math.random() * 15, 90);
            progressBar.style.width = progress + '%';
        }, 200);

        const res = await fetch(`${API_BASE}/statements/upload`, {
            method: 'POST',
            body: formData,
        });

        clearInterval(progressInterval);
        progressBar.style.width = '100%';

        if (res.ok) {
            const data = await res.json();
            statusText.textContent = `✓ Uploaded! Processing statement...`;
            setTimeout(() => {
                uploadZone.style.display = 'block';
                progressDiv.style.display = 'none';
                loadStatements();
            }, 2000);
        } else {
            throw new Error('Upload failed');
        }
    } catch (err) {
        statusText.textContent = `✗ Upload failed: ${err.message}`;
        setTimeout(() => {
            uploadZone.style.display = 'block';
            progressDiv.style.display = 'none';
        }, 3000);
    }
}

async function loadStatements() {
    const data = await api(`/statements?user_id=${USER_ID}`);
    const container = document.getElementById('statementsContainer');

    if (data?.statements?.length) {
        container.innerHTML = data.statements.map(s => `
            <div class="statement-item">
                <div class="stmt-info">
                    <span class="stmt-name">${s.file_name}</span>
                    <span class="stmt-meta">${s.bank_name || 'Unknown Bank'} · ${s.total_transactions || 0} transactions · ${formatDate(s.uploaded_at)}</span>
                </div>
                <span class="stmt-status stmt-${s.status}">${s.status}</span>
            </div>
        `).join('');
    } else {
        container.innerHTML = '<p class="empty-state">No statements uploaded yet</p>';
    }
}

// ═══════════════════════════════════════════════════════
// Transactions
// ═══════════════════════════════════════════════════════

let txnPage = 0;
const TXN_LIMIT = 20;

document.getElementById('applyFilters')?.addEventListener('click', () => {
    txnPage = 0;
    loadTransactions();
});

async function loadTransactions() {
    const category = document.getElementById('filterCategory').value;
    const type = document.getElementById('filterType').value;
    const merchant = document.getElementById('filterMerchant').value;

    let url = `/transactions?user_id=${USER_ID}&skip=${txnPage * TXN_LIMIT}&limit=${TXN_LIMIT}`;
    if (category) url += `&category=${category}`;
    if (type) url += `&transaction_type=${type}`;
    if (merchant) url += `&merchant=${encodeURIComponent(merchant)}`;

    const data = await api(url);
    const tbody = document.getElementById('allTransactionsBody');

    if (data?.transactions?.length) {
        tbody.innerHTML = data.transactions.map(t => `
            <tr>
                <td>${formatDate(t.transaction_date)}</td>
                <td>${t.description || '-'}</td>
                <td>${t.merchant_name || '-'}</td>
                <td><span class="badge badge-category">${t.category || 'N/A'}</span></td>
                <td style="font-weight:600">${formatCurrency(t.amount)}</td>
                <td><span class="badge badge-${t.transaction_type}">${t.transaction_type}</span></td>
                <td>${t.is_anomaly ? '<span class="badge badge-anomaly">⚠</span>' : '<span class="badge badge-normal">✓</span>'}</td>
            </tr>
        `).join('');

        // Pagination
        const totalPages = Math.ceil(data.total / TXN_LIMIT);
        const pagDiv = document.getElementById('transactionsPagination');
        pagDiv.innerHTML = '';
        for (let i = 0; i < totalPages && i < 10; i++) {
            const btn = document.createElement('button');
            btn.textContent = i + 1;
            if (i === txnPage) btn.classList.add('active');
            btn.onclick = () => { txnPage = i; loadTransactions(); };
            pagDiv.appendChild(btn);
        }
    } else {
        tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No transactions found</td></tr>';
        document.getElementById('transactionsPagination').innerHTML = '';
    }
}

// ═══════════════════════════════════════════════════════
// Analytics
// ═══════════════════════════════════════════════════════

async function loadAnalytics() {
    const [spending, patterns, merchants] = await Promise.all([
        api(`/analytics/spending?user_id=${USER_ID}&period=monthly`),
        api(`/analytics/patterns?user_id=${USER_ID}`),
        api(`/analytics/merchants?user_id=${USER_ID}`),
    ]);

    // Pie chart
    if (spending?.breakdown?.length) {
        destroyChart('analyticsPieChart');
        const ctx = document.getElementById('analyticsPieChart').getContext('2d');
        chartInstances['analyticsPieChart'] = new Chart(ctx, {
            type: 'pie',
            data: {
                labels: spending.breakdown.map(b => b.category),
                datasets: [{
                    data: spending.breakdown.map(b => b.total_amount),
                    backgroundColor: CHART_COLORS,
                    borderWidth: 0,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#8b8fa3', font: { family: 'Inter', size: 11 }, padding: 10 },
                    },
                },
            },
        });
    }

    // Bar chart
    if (spending?.trend?.length) {
        destroyChart('analyticsBarChart');
        const ctx = document.getElementById('analyticsBarChart').getContext('2d');
        chartInstances['analyticsBarChart'] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: spending.trend.map(t => t.period),
                datasets: [{
                    label: 'Spending',
                    data: spending.trend.map(t => t.amount),
                    backgroundColor: 'rgba(139, 92, 246, 0.6)',
                    borderColor: '#8b5cf6',
                    borderWidth: 1,
                    borderRadius: 6,
                }],
            },
            options: {
                ...chartDefaults,
                plugins: { legend: { display: false } },
            },
        });
    }

    // Insights
    const grid = document.getElementById('insightsGrid');
    if (patterns?.insights?.length) {
        grid.innerHTML = '<h3 style="grid-column:1/-1;margin-bottom:0.5rem">Spending Insights</h3>' +
            patterns.insights.map(i => `
                <div class="insight-card">
                    <div class="insight-type">${i.type.replace(/_/g, ' ')}</div>
                    <div class="insight-message">${i.message}</div>
                </div>
            `).join('');
    }

    // Merchants table
    const tbody = document.getElementById('merchantsBody');
    if (merchants?.merchants?.length) {
        tbody.innerHTML = merchants.merchants.map(m => `
            <tr>
                <td style="font-weight:500">${m.merchant}</td>
                <td>${formatCurrency(m.total_spent)}</td>
                <td>${m.transaction_count}</td>
                <td>${formatCurrency(m.avg_amount)}</td>
                <td>${m.percentage}%</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="5" class="empty-state">No merchant data</td></tr>';
    }
}

// ═══════════════════════════════════════════════════════
// Anomalies
// ═══════════════════════════════════════════════════════

async function loadAnomalies() {
    const data = await api(`/analytics/anomalies?user_id=${USER_ID}`);
    if (!data) return;

    document.getElementById('anomalyCount').textContent = data.anomaly_count || 0;
    document.getElementById('anomalyRate').textContent = (data.anomaly_rate || 0) + '%';
    document.getElementById('anomalyTotalAmount').textContent = formatCurrency(
        data.anomalies?.reduce((s, a) => s + (a.amount || 0), 0)
    );

    const tbody = document.getElementById('anomaliesBody');
    if (data.anomalies?.length) {
        tbody.innerHTML = data.anomalies.map(a => `
            <tr>
                <td>${formatDate(a.transaction_date)}</td>
                <td>${a.description}</td>
                <td style="font-weight:600;color:#f87171">${formatCurrency(a.amount)}</td>
                <td><span class="badge badge-anomaly">${(a.anomaly_score || 0).toFixed(3)}</span></td>
                <td style="font-size:0.82rem;color:var(--text-secondary)">${a.explanation || '-'}</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="5" class="empty-state">No anomalies detected — your transactions look clean! 🎉</td></tr>';
    }
}

// ═══════════════════════════════════════════════════════
// Predictions
// ═══════════════════════════════════════════════════════

async function loadPredictions() {
    const [forecast, budget, recurring] = await Promise.all([
        api('/predictions/forecast', {
            method: 'POST',
            body: JSON.stringify({ user_id: USER_ID, months: 1 }),
        }),
        api(`/predictions/budget?user_id=${USER_ID}`),
        api(`/predictions/recurring?user_id=${USER_ID}`),
    ]);

    // Forecast stats
    if (forecast) {
        document.getElementById('forecastTotal').textContent = formatCurrency(forecast.predicted_total);
        document.getElementById('forecastDaily').textContent = formatCurrency(
            (forecast.predicted_total || 0) / 30
        );
        document.getElementById('forecastRange').textContent =
            `${formatCurrency(forecast.confidence_lower)} – ${formatCurrency(forecast.confidence_upper)}`;

        // Forecast chart
        if (forecast.by_category) {
            destroyChart('forecastChart');
            const cats = Object.entries(forecast.by_category);
            const ctx = document.getElementById('forecastChart').getContext('2d');
            chartInstances['forecastChart'] = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: cats.map(([k]) => k),
                    datasets: [{
                        label: 'Predicted Spending',
                        data: cats.map(([, v]) => v),
                        backgroundColor: CHART_COLORS.slice(0, cats.length),
                        borderRadius: 6,
                    }],
                },
                options: {
                    ...chartDefaults,
                    indexAxis: 'y',
                    plugins: { legend: { display: false } },
                },
            });
        }
    }

    // Budget recommendations
    const recDiv = document.getElementById('budgetRecommendations');
    if (budget?.recommendations?.length) {
        recDiv.innerHTML = budget.recommendations.map(r => `
            <div class="recommendation-item">
                <div class="rec-category">${r.category}</div>
                <div class="rec-message">
                    Current: ${formatCurrency(r.current_monthly)} · Recommended: ${formatCurrency(r.recommended_monthly)}
                    ${r.status === 'over_budget' ? '<span style="color:#f87171;font-weight:600"> ▲ Over budget</span>' : '<span style="color:#34d399;font-weight:600"> ✓ On track</span>'}
                </div>
            </div>
        `).join('');
    } else {
        recDiv.innerHTML = '<p class="empty-state">Not enough data for recommendations</p>';
    }

    // Recurring payments
    const tbody = document.getElementById('recurringBody');
    if (recurring?.recurring_payments?.length) {
        tbody.innerHTML = recurring.recurring_payments.map(r => `
            <tr>
                <td style="font-weight:500">${r.description}</td>
                <td>${formatCurrency(r.amount)}</td>
                <td><span class="badge badge-category">${r.frequency}</span></td>
                <td>${r.next_expected ? formatDate(r.next_expected) : '-'}</td>
                <td>${(r.confidence * 100).toFixed(0)}%</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="5" class="empty-state">No recurring payments detected</td></tr>';
    }
}

// ═══════════════════════════════════════════════════════
// Health Check
// ═══════════════════════════════════════════════════════

async function checkHealth() {
    try {
        const res = await fetch('/health');
        const data = await res.json();
        const badge = document.getElementById('modelStatus');

        if (data.status === 'healthy') {
            badge.querySelector('.status-dot').classList.add('active');
            badge.querySelector('span:last-child').textContent = 'Models Ready';
        } else {
            badge.querySelector('.status-dot').classList.add('error');
            badge.querySelector('span:last-child').textContent = 'Models Unavailable';
        }
    } catch {
        const badge = document.getElementById('modelStatus');
        badge.querySelector('.status-dot').classList.add('error');
        badge.querySelector('span:last-child').textContent = 'API Offline';
    }
}

// ═══════════════════════════════════════════════════════
// Initialize
// ═══════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    checkHealth();
    loadDashboard();
});
