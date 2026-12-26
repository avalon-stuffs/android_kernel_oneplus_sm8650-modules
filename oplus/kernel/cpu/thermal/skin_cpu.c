// SPDX-License-Identifier: GPL-2.0-only
/*
 * Skin temperature based CPU speed limits with a burst allowance.
 *
 * Every shell temperature step has a sustained and a burst speed limit. The
 * burst limit applies while there is credit left. Credit fills up at the
 * step's budget and drains with the estimated CPU power, so short bursts run
 * fast and long loads end up at the sustained limit.
 *
 * When the shell temperature is stuck, the limits of the hottest step apply
 * until it updates again.
 *
 * shortcut: 43 C and up, and the GPU, are still left to thermal-engine.
 */
#include <linux/cpufreq.h>
#include <linux/energy_model.h>
#include <linux/err.h>
#include <linux/ktime.h>
#include <linux/math64.h>
#include <linux/module.h>
#include <linux/pm_qos.h>
#include <linux/thermal.h>
#include <linux/workqueue.h>

#define PERIOD_MS	250
#define RETRY_MS	1000
#define HYST_MC		2000
#define STALE_MS	60000
#define BATT_READ_MS	5000
#define MAX_CLUSTERS	4

/* horae_shell_temp.ko */
s64 get_shell_temp_age_ms(void);

static bool burst = true;
module_param(burst, bool, 0644);
MODULE_PARM_DESC(burst, "Allow the burst limits");

static bool performance;
module_param(performance, bool, 0644);
MODULE_PARM_DESC(performance, "Use the higher sustained limits of performance mode");

static int credit_max = 5000;
module_param(credit_max, int, 0644);
MODULE_PARM_DESC(credit_max, "Burst allowance (mJ, estimated)");

/* Read-only state for testing */
static int credit;
module_param(credit, int, 0444);
static int power;
module_param(power, int, 0444);
static int step;
module_param(step, int, 0444);
static bool bursting = true;
module_param(bursting, bool, 0444);
static bool stale;
module_param(stale, bool, 0444);
static int stuck_count;
module_param(stuck_count, int, 0444);
static int batt_rise;
module_param(batt_rise, int, 0444);

static int stale_rise = 2000;
module_param(stale_rise, int, 0644);
MODULE_PARM_DESC(stale_rise, "Battery warming without a shell update that means it is stuck (mC)");

struct skin_step {
	int temp;			/* mC */
	int budget;			/* mW, refills the credit */
	int sustained[MAX_CLUSTERS];	/* kHz */
	int burst[MAX_CLUSTERS];
	int performance[MAX_CLUSTERS];	/* sustained, in performance mode */
};

/* cliffs / avalon (3 clusters: policy0, policy3, policy7) */
static const struct skin_step cliffs_steps[] = {
	{ INT_MIN, 500, { INT_MAX, INT_MAX, INT_MAX },
	  { INT_MAX, INT_MAX, INT_MAX }, { INT_MAX, INT_MAX, INT_MAX } },
	{ 33000,   400, { 1843200, 2361600, 2150400 },
	  { 1900800, 2572800, 2668800 }, { INT_MAX, INT_MAX, INT_MAX } },
	{ 35000,   150, { 1478400, 2073600, 1900800 },
	  { 1843200, 2572800, 2668800 }, { 1708800, 2361600, 2304000 } },
	{ 39000,   100, { 1478400, 1920000, 1766400 },
	  { 1843200, 2361600, 2150400 }, { 1593600, 2188800, 2150400 } },
	{ 43000,   0,   { 1344000, 1920000, 1766400 },
	  { 1344000, 1920000, 1766400 }, { 1344000, 1920000, 1766400 } },
};

/* pineapple / sm8650 (4 clusters: policy0, policy2, policy5, policy7) */
static const struct skin_step pineapple_steps[] = {
	{ INT_MIN, 500, { INT_MAX, INT_MAX, INT_MAX, INT_MAX },
	  { INT_MAX, INT_MAX, INT_MAX, INT_MAX },
	  { INT_MAX, INT_MAX, INT_MAX, INT_MAX } },
	{ 33000,   400, { 1804800, 2188800, 2188800, 2188800 },
	  { 2131200, 2707200, 2707200, 3187200 },
	  { INT_MAX, INT_MAX, INT_MAX, INT_MAX } },
	{ 35000,   150, { 1536000, 2073600, 2073600, 2073600 },
	  { 2131200, 2707200, 2707200, 3187200 },
	  { 1804800, 2707200, 2707200, 2707200 } },
	{ 39000,   100, { 1344000, 1843200, 1843200, 1843200 },
	  { 1804800, 2188800, 2188800, 2188800 },
	  { 1651200, 2188800, 2188800, 2188800 } },
	{ 43000,   0,   { 1344000, 1612800, 1612800, 1593600 },
	  { 1344000, 1612800, 1612800, 1593600 },
	  { 1344000, 1612800, 1612800, 1593600 } },
};

static struct cluster {
	int cpu;
	int cap;
	struct cpufreq_policy *policy;
	struct freq_qos_request req;
	u64 idle[NR_CPUS];
	u64 wall[NR_CPUS];
} clusters[MAX_CLUSTERS];

static const struct skin_step *steps = cliffs_steps;
static int nr_steps = ARRAY_SIZE(cliffs_steps);
static int nr_clusters;

static const char * const shell_names[] = {
	"shell_front", "shell_frame", "shell_back",
};
static struct thermal_zone_device *shell[ARRAY_SIZE(shell_names)];
static struct thermal_zone_device *batt;
static ktime_t last, batt_read;
static int batt_ref;
static bool ready;

static void skin_work_fn(struct work_struct *work);
static DECLARE_DEFERRABLE_WORK(skin_work, skin_work_fn);

/* Estimated power of a cluster in mW: energy model power times busy time */
static int cluster_power(struct cluster *c)
{
	struct em_perf_domain *pd = em_cpu_get(c->cpu);
	unsigned int freq = cpufreq_quick_get(c->cpu);
	struct em_perf_state *table;
	unsigned long pwr = 0;
	bool microwatts;
	u64 idle, wall, d_idle, d_wall, sum = 0;
	int i, cpu;

	if (!pd)
		return 0;

	rcu_read_lock();
	microwatts = pd->flags & EM_PERF_DOMAIN_MICROWATTS;
	table = pd->table;
	for (i = 0; i < pd->nr_perf_states; i++) {
		pwr = table[i].power;
		if (table[i].frequency >= freq)
			break;
	}
	rcu_read_unlock();

	for_each_cpu(cpu, c->policy->related_cpus) {
		idle = get_cpu_idle_time(cpu, &wall, 0);
		d_idle = idle - c->idle[cpu];
		d_wall = wall - c->wall[cpu];
		c->idle[cpu] = idle;
		c->wall[cpu] = wall;
		if (d_wall && d_idle < d_wall)
			sum += div64_u64((d_wall - d_idle) * pwr, d_wall);
	}

	return microwatts ? div_u64(sum, 1000) : sum;
}

/*
 * horae only writes when the value changes, so a quiet shell temperature is
 * normal. It is stuck when the battery got warmer since the last write.
 */
static bool shell_stale(ktime_t now)
{
	s64 age = get_shell_temp_age_ms();
	bool written = age <= ktime_ms_delta(now, last);
	int t;

	if (!written && (age < STALE_MS ||
			 ktime_ms_delta(now, batt_read) < BATT_READ_MS))
		return stale;

	batt_read = now;
	if (thermal_zone_get_temp(batt, &t))
		return stale;
	if (written)
		batt_ref = t;
	batt_rise = t - batt_ref;
	return batt_rise >= stale_rise;
}

static int shell_temp(ktime_t now)
{
	int i, t, max = INT_MIN;
	bool old = shell_stale(now);

	if (old != stale) {
		stale = old;
		stuck_count += old;
		pr_warn("skin_cpu: shell temperature %s\n",
			old ? "is stuck, limiting as if hot" : "is updating again");
	}

	/* Limit as if hot when the temperature is stuck or can't be read */
	if (old)
		return INT_MAX;
	for (i = 0; i < ARRAY_SIZE(shell); i++) {
		if (thermal_zone_get_temp(shell[i], &t))
			return INT_MAX;
		max = max(max, t);
	}
	return max;
}

static void skin_update(void)
{
	ktime_t now = ktime_get();
	int temp = shell_temp(now), s = step, i, p = 0;
	/* The timer is deferrable, long idle gaps only refill the credit */
	int ms = min_t(s64, ktime_ms_delta(now, last), 60000);

	last = now;

	while (s < nr_steps - 1 && temp >= steps[s + 1].temp)
		s++;
	while (s > 0 && temp < steps[s].temp - HYST_MC)
		s--;
	step = s;

	for (i = 0; i < nr_clusters; i++)
		p += cluster_power(&clusters[i]);
	power = p;

	credit = clamp_t(s64, credit + div_s64((s64)(steps[s].budget - p) * ms, 1000),
			 0, credit_max);
	if (!credit)
		bursting = false;
	else if (credit >= credit_max / 2)
		bursting = true;

	for (i = 0; i < nr_clusters; i++) {
		int cap = burst && bursting ? steps[s].burst[i] : steps[s].sustained[i];

		if (performance)
			cap = max(cap, steps[s].performance[i]);

		if (cap != clusters[i].cap) {
			clusters[i].cap = cap;
			freq_qos_update_request(&clusters[i].req, cap);
		}
	}
}

static void skin_cpu_release(void)
{
	int i;

	for (i = 0; i < nr_clusters; i++) {
		if (freq_qos_request_active(&clusters[i].req))
			freq_qos_remove_request(&clusters[i].req);
		if (clusters[i].policy)
			cpufreq_cpu_put(clusters[i].policy);
		clusters[i].policy = NULL;
	}
}

static int skin_cpu_setup(void)
{
	static const int cliffs_cpus[] = { 0, 3, 7 };
	static const int pineapple_cpus[] = { 0, 2, 5, 7 };
	struct cpufreq_policy *probe;
	const int *cpus;
	int i, ret;

	for (i = 0; i < ARRAY_SIZE(shell); i++) {
		shell[i] = thermal_zone_get_zone_by_name(shell_names[i]);
		if (IS_ERR(shell[i]))
			return PTR_ERR(shell[i]);
	}

	batt = thermal_zone_get_zone_by_name("battery");
	if (IS_ERR(batt))
		return PTR_ERR(batt);
	ret = thermal_zone_get_temp(batt, &batt_ref);
	if (ret)
		return ret;

	probe = cpufreq_cpu_get(2);
	if (!probe)
		return -ENODEV;
	if (probe->cpu == 2) {
		cpus = pineapple_cpus;
		nr_clusters = ARRAY_SIZE(pineapple_cpus);
		steps = pineapple_steps;
		nr_steps = ARRAY_SIZE(pineapple_steps);
	} else {
		cpus = cliffs_cpus;
		nr_clusters = ARRAY_SIZE(cliffs_cpus);
		steps = cliffs_steps;
		nr_steps = ARRAY_SIZE(cliffs_steps);
	}
	cpufreq_cpu_put(probe);

	for (i = 0; i < nr_clusters; i++) {
		struct cluster *c = &clusters[i];

		c->cpu = cpus[i];
		c->cap = INT_MAX;
		c->policy = cpufreq_cpu_get(c->cpu);
		if (!c->policy) {
			ret = -ENODEV;
			goto err;
		}
		ret = freq_qos_add_request(&c->policy->constraints, &c->req,
					   FREQ_QOS_MAX, INT_MAX);
		if (ret < 0)
			goto err;
		cluster_power(c);
	}

	credit = credit_max;
	last = batt_read = ktime_get();
	return 0;

err:
	skin_cpu_release();
	return ret;
}

static void skin_work_fn(struct work_struct *work)
{
	/* At boot the battery and shell zones can show up after this module */
	if (!ready && !skin_cpu_setup()) {
		ready = true;
		pr_info("skin_cpu: ready\n");
	}
	if (ready)
		skin_update();

	queue_delayed_work(system_freezable_power_efficient_wq, &skin_work,
			   msecs_to_jiffies(ready ? PERIOD_MS : RETRY_MS));
}

static int __init skin_cpu_init(void)
{
	queue_delayed_work(system_freezable_power_efficient_wq, &skin_work, 0);
	return 0;
}

static void __exit skin_cpu_exit(void)
{
	cancel_delayed_work_sync(&skin_work);
	skin_cpu_release();
}

module_init(skin_cpu_init);
module_exit(skin_cpu_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Skin temperature based CPU speed limits with a burst allowance");
