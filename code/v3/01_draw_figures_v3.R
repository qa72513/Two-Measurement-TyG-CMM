args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript 01_draw_figures_v3.R PROJECT_ROOT")
root <- normalizePath(args[1], winslash = "/", mustWork = TRUE)
tab <- file.path(root, "output", "tables")
out <- file.path(root, "output_v3", "figures")
deliv <- file.path(root, "delivery_v3")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
dir.create(deliv, recursive = TRUE, showWarnings = FALSE)

rd <- function(name) read.csv(file.path(tab, name), stringsAsFactors = FALSE, check.names = FALSE)
black <- "#000000"
ink <- "#3E5B85"
blue <- "#3283A6"
teal <- "#0E8B88"
orange <- "#E37632"
red <- "#AA3844"
purple <- "#885287"
gold <- "#F2C81C"
lightblue <- "#F8E288"
lightteal <- "#CAE462"
lightorange <- "#E29099"
lightgrey <- "#F2F2F2"
midgrey <- "#D9CC97"
white <- "#FFFFFF"

open_png <- function(filename, width = 9, height = 6.2) {
  grDevices::png(file.path(out, filename), width = width, height = height,
                 units = "in", res = 300, type = "cairo", bg = "white")
  par(family = "sans", col = black, col.axis = black, col.lab = black,
      col.main = black, fg = black, las = 1)
}
close_png <- function() invisible(dev.off())
panel <- function(x) mtext(x, side = 3, line = 0.5, adj = 0, font = 2, cex = 1.05, col = black)
parse_est <- function(x) {
  z <- regmatches(x, gregexpr("[0-9]+\\.[0-9]+", x))[[1]]
  as.numeric(z[1:3])
}
ci_segments <- function(x0, x1, y, col = black, lwd = 1.5) {
  segments(x0, y, x1, y, col = col, lwd = lwd)
  segments(x0, y - 0.10, x0, y + 0.10, col = col, lwd = lwd)
  segments(x1, y - 0.10, x1, y + 0.10, col = col, lwd = lwd)
}
box2 <- function(x, y, w, h, label, fill, cex = 0.9, font = 1) {
  rect(x - w/2, y - h/2, x + w/2, y + h/2, col = fill, border = ink, lwd = 1.4)
  text(x, y, label, cex = cex, col = black, font = font)
}
connect <- function(x0, y0, x1, y1) arrows(x0, y0, x1, y1, length = 0.08, lwd = 1.4, col = black)

# Figure 1: editable-study-flow companion drawn independently in base R.
open_png("Figure01_Technical_Route.png", 10, 7)
par(mar = c(0.5, 0.5, 2.2, 0.5))
plot.new(); plot.window(xlim = c(0, 100), ylim = c(0, 100))
title("Two-measurement TyG study design and validation architecture", cex.main = 1.25)
box2(23, 88, 36, 13, "NHANES 2005–2010, 2015–2018\nCross-sectional fasting subsample\nn = 11,181; CMM = 1,556", lightblue, 0.95, 2)
box2(76, 88, 39, 13, "CHARLS 2011–2020\nFasting TyG in 2011 and 2015\nRepeated disease states and mortality", lightteal, 0.95, 2)
box2(23, 70, 35, 10, "Survey-weighted association\nRCS, quartiles and disease count", "#F8E288", 0.9)
box2(58, 70, 26, 10, "Two-measurement exposure\nRemote | Current | Mean\nChange | Joint patterns", "#CAE462", 0.85)
box2(86, 70, 22, 10, "CMM states\n0 | 1 | CMM | Death\nInterval follow-up", "#CAE462", 0.85)
connect(23, 81.5, 23, 75.5); connect(70, 81.5, 58, 75.5); connect(82, 81.5, 86, 75.5)
box2(18, 49, 29, 12, "Longitudinal association\nLandmark logistic models\n20 multiple imputations", lightorange)
box2(50, 49, 27, 12, "Disease progression\nDiscrete-wave multistate models\nCause-specific and Fine–Gray models", lightorange, 0.85)
box2(82, 49, 28, 12, "Strict prediction landmark\nn = 2,423; events = 237\n360 communities", lightorange)
connect(53, 65, 20, 55.5); connect(58, 65, 50, 55.5); connect(62, 65, 80, 55.5); connect(86, 65, 50, 55.5)
box2(24, 27, 38, 12, "Leakage-resistant internal validation\n20 × 10-fold individual CV | 20 × 5-fold community CV\nTraining-fold imputation and paired comparisons", "#A7BB81", 0.85)
box2(72, 27, 43, 12, "Performance and transport\nAUC | Brier | Calibration | NRI | IDI | Net benefit\nIPCW metrics | Temporal and cross-sectional transport", "#A7BB81", 0.85)
connect(82, 43, 31, 33.5); connect(50, 43, 67, 33.5)
box2(49, 8, 86, 11, "Interpretation: epidemiological association, transition-specific patterns and incremental prediction\nClinical enrichment ΔAUC = 0.0835 | Residual mean-TyG ΔAUC = 0.0034 (95% CI −0.0016 to 0.0080)", ink, 0.95, 2)
rect(6, 2.5, 92, 13.5, border = NA, col = ink)
text(49, 8, "Epidemiological association + transition pathways + incremental prediction\nClinical enrichment ΔAUC = 0.0835 | Mean-TyG residual ΔAUC = 0.0034 (95% CI −0.0016 to 0.0080)", col = white, cex = 0.95, font = 2)
connect(24, 20.5, 39, 14); connect(72, 20.5, 59, 14)
close_png()

# Figure 2: NHANES dose response and prevalence.
rcs <- rd("nhanes_tyg_rcs_curve.csv")
prev <- rd("nhanes_weighted_cmm_prevalence.csv")
prev <- prev[grepl("TyG Q", prev$group), ]
open_png("Figure02_NHANES_Dose_Response.png", 9.5, 5.3)
par(mfrow = c(1, 2), mar = c(4.4, 4.6, 3, 1.1), mgp = c(2.7, 0.8, 0))
plot(rcs$tyg, 100 * rcs$weighted_predicted_cmm_probability, type = "l", lwd = 2.6,
     col = blue, xlab = "Triglyceride–glucose index", ylab = "Adjusted predicted CMM probability (%)",
     main = "Restricted cubic spline", ylim = c(0, max(100 * rcs$weighted_predicted_cmm_probability) * 1.10))
polygon(c(rcs$tyg, rev(rcs$tyg)), c(rep(0, nrow(rcs)), rev(100 * rcs$weighted_predicted_cmm_probability)),
        col = "#F8E28888", border = NA)
lines(rcs$tyg, 100 * rcs$weighted_predicted_cmm_probability, lwd = 2.6, col = blue)
abline(v = quantile(rcs$tyg, c(0.25, 0.5, 0.75)), lty = 3, col = midgrey)
text(min(rcs$tyg), max(100 * rcs$weighted_predicted_cmm_probability) * 1.04,
     "Nonlinearity P = 0.004", pos = 4, cex = 0.9)
panel("A")
b <- barplot(prev$weighted_cmm_percent, names.arg = gsub("TyG ", "", prev$group),
             col = c("#F8E288", "#F2C81C", "#E37632", "#780205"), border = ink,
             ylab = "Survey-weighted CMM prevalence (%)", ylim = c(0, 25), main = "Observed prevalence gradient")
text(b, prev$weighted_cmm_percent + 0.8, sprintf("%.1f%%", prev$weighted_cmm_percent), cex = 0.95, font = 2)
for (i in seq_along(b)) text(b[i], 1.1, paste0("n = ", prev$n[i]), cex = 0.75,
                            col = ifelse(i == 4, white, black))
panel("B")
close_png()

# Figure 3: joint-pattern bubble plot; area encodes sample size.
assoc <- rd("Table2_primary_associations.csv")
tr <- assoc[assoc$exposure == "TyG_joint_trajectory", ]
ests <- t(vapply(tr$effect_95ci, parse_est, numeric(3)))
ests <- rbind(c(1, 1, 1), ests)
rates <- rd("charls_mixed_trajectory_event_rates.csv")
ord <- c("stable_low", "decreasing", "increasing", "stable_high")
rates <- rates[match(ord, rates$tyg_trajectory), ]
labels <- c("Stable low", "Decreasing", "Increasing", "Stable high")
open_png("Figure03_CHARLS_Joint_Patterns.png", 9.5, 5.8)
par(mar = c(5.2, 7.0, 3.6, 1.4), mgp = c(3.2, 0.8, 0))
yy <- 4:1
plot(NA, xlim = c(0, 45), ylim = c(0.35, 4.65), axes = FALSE,
     xlab = "Observed CMM incidence (%)", ylab = "", main = "Joint TyG patterns: incidence and adjusted association")
axis(1, at = seq(0, 40, 10)); axis(2, at = 1:4, labels = rev(labels)); box(col = midgrey)
segments(0, yy, rates$event_percent, yy, col = midgrey, lwd = 2)
points(rates$event_percent, yy, pch = 21, bg = c(teal, gold, orange, red),
       cex = 2.8 * sqrt(rates$n / max(rates$n)), col = black, lwd = 1.2)
for (i in 1:4) {
  lab <- ifelse(i == 1, "Reference", sprintf("OR %.2f (%.2f–%.2f)", ests[i,1], ests[i,2], ests[i,3]))
  text(31.0, yy[i], lab, adj = 0, cex = 0.90, col = black)
  text(rates$event_percent[i], yy[i] + 0.20, sprintf("%.1f%%", rates$event_percent[i]), cex = 0.72,
       col = black, font = 2)
}
mtext("Bubble area represents analytic sample size; labels show adjusted OR (95% CI)", side = 3, line = 0.2, adj = 1, cex = 0.75, col = black)
legend("bottomright", legend = c("Stable low", "Decreasing", "Increasing", "Stable high"),
       pt.bg = c(teal, gold, orange, red), pch = 21, col = black, bty = "n", cex = 0.78, text.col = black)
close_png()

# Figure 4: transition network and effect sizes.
ms <- rd("Table3_multistate_transitions.csv")
ms <- ms[ms$model == "M3_plus_lifestyle_anthropometry", ]
ms <- ms[match(c("0_to_1", "0_to_CMM", "0_to_Death", "1_to_CMM", "1_to_Death", "CMM_to_Death"), ms$exposure), ]
open_png("Figure04_Multistate_Transitions.png", 10, 5.8)
layout(matrix(c(1, 2), 1, 2), widths = c(0.9, 1.25))
par(mar = c(1, 1, 3, 1))
plot.new(); plot.window(c(0, 100), c(0, 100)); title("Disease-state structure")
box2(20, 82, 26, 13, "Disease-free\n(state 0)", lightteal, 1, 2)
box2(72, 82, 28, 13, "Single disease\n(state 1)", lightblue, 1, 2)
box2(48, 48, 30, 13, "CMM\n(≥2 diseases)", lightorange, 1, 2)
box2(48, 12, 26, 12, "Death", "#D9CC97", 1, 2)
connect(34, 82, 57, 82); text(46, 87, "0 → 1", cex = 0.85)
connect(16, 75, 39, 55); text(18, 62, "0 → CMM", cex = 0.8, srt = 90)
connect(62, 75, 54, 55); text(69, 62, "1 → CMM", cex = 0.8, srt = 90)
connect(13, 75, 39, 18); text(10, 41, "0 → Death", cex = 0.8, srt = 80)
connect(79, 75, 57, 18); text(85, 41, "1 → Death", cex = 0.8, srt = -80)
connect(48, 41, 48, 18.5); text(53, 29, "CMM → Death", cex = 0.8)
panel("A")
par(mar = c(5.0, 7.0, 3.5, 1.2), mgp = c(3.4, 0.8, 0))
translab <- c("0 → 1", "0 → CMM", "0 → Death", "1 → CMM", "1 → Death", "CMM → Death")
logor <- log(ms$or); loglo <- log(ms$ci_low); loghi <- log(ms$ci_high)
plot(NA, xlim = c(-0.15, 0.46), ylim = c(0.4, 6.6), xlab = "OR per SD higher TyG (log scale; bars centred at 1.00)", ylab = "", axes = FALSE,
     main = "Diverging transition effects")
axis(1, at = log(c(0.90, 1.00, 1.10, 1.20, 1.30, 1.50)), labels = c("0.90", "1.00", "1.10", "1.20", "1.30", "1.50"))
axis(2, at = 1:6, labels = rev(translab)); box(col = midgrey); abline(v = 0, lty = 2, col = black)
barcols <- c(teal, teal, teal, orange, orange, red)
for (i in seq_len(nrow(ms))) {
  yy <- 7 - i
  rect(0, yy - 0.27, logor[i], yy + 0.27, col = barcols[i], border = black)
  segments(loglo[i], yy, loghi[i], yy, col = black, lwd = 1.2)
  text(logor[i], yy, sprintf("%.2f", ms$or[i]), cex = 0.78,
       col = ifelse(abs(logor[i]) > 0.10, white, black), font = 2)
}
mtext("Bars show log(OR); horizontal whiskers show 95% CI", side = 3, line = 0.2, adj = 1, cex = 0.72, col = black)
panel("B")
close_png()

# Figure 5: model-standardised state occupancy as stacked areas.
occ <- rd("Table3_predicted_state_occupancy.csv")
open_png("Figure05_State_Occupancy.png", 9.5, 5.4)
par(mfrow = c(1, 2), mar = c(7.2, 4.6, 3, 1.2), mgp = c(2.8, 0.8, 0))
state_ord <- c("0", "1", "CMM", "Death")
state_lab <- c("Disease-free", "Single disease", "CMM", "Death")
cols <- c(lightteal, lightblue, orange, "#3E5B85")
for (yr in c(2015, 2020)) {
  z <- occ[occ$year == yr, ]
  mat <- sapply(state_ord, function(s) z$estimate_percent[z$state == s][match(paste0("Q", 1:4), z$tyg_quartile[z$state == s])])
  cum <- t(apply(mat, 1, cumsum))
  plot(NA, xlim = c(1, 4), ylim = c(0, 100), xlab = "TyG quartile", ylab = "Predicted state occupancy (%)",
       main = paste0("Year ", yr), xaxt = "n")
  axis(1, at = 1:4, labels = paste0("Q", 1:4))
  x <- 1:4
  for (j in 4:1) {
    upper <- cum[, j]
    lower <- if (j == 1) rep(0, 4) else cum[, j - 1]
    polygon(c(x, rev(x)), c(upper, rev(lower)), col = cols[j], border = white, lwd = 1.2)
  }
  lines(x, cum[, 3], col = black, lwd = 1.4)
  text(4, mat[4,3]/2 + cum[4,2], sprintf("CMM %.2f%%", mat[4,3]), adj = 1, cex = 0.8,
       col = ifelse(yr == 2020, black, black), font = 2)
  panel(ifelse(yr == 2015, "A", "B"))
}
legend("bottom", inset = c(0, -0.43), xpd = NA, legend = state_lab, fill = cols,
       border = ink, ncol = 4, bty = "n", cex = 0.75, text.col = black)
close_png()

# Figure 6: competing-risk heat map.
cr <- rd("Table4_competing_risks_and_sensitivity.csv")
cr <- cr[cr$model == "M3" & cr$time_rule == "Midpoint", ]
cr <- cr[cr$exposure %in% c("cause_cmm_tyg_2011", "cause_cmm_tyg_mean", "cause_death_tyg_2011", "cause_death_tyg_mean", "finegray_tyg_2011", "finegray_tyg_mean"), ]
cr$outcome_label <- ifelse(grepl("death", cr$exposure), "Death: cause-specific HR",
                           ifelse(grepl("finegray", cr$exposure), "CMM: subdistribution HR", "CMM: cause-specific HR"))
pops <- c("baseline", "mixed", "strict"); outcomes <- c("CMM: cause-specific HR", "CMM: subdistribution HR", "Death: cause-specific HR")
open_png("Figure06_Competing_Risks.png", 8.8, 5.6)
par(mar = c(5, 13.5, 3, 1.5), mgp = c(2.8, 0.8, 0))
plot(NA, xlim = c(0.5, 3.5), ylim = c(0.5, 3.5), axes = FALSE, xlab = "CHARLS analysis population", ylab = "", main = "Adjusted hazard estimates per SD TyG")
axis(1, at = 1:3, labels = c("Baseline", "Mixed landmark", "Strict landmark"))
axis(2, at = 1:3, labels = outcomes); box(col = midgrey)
for (i in seq_along(pops)) for (j in seq_along(outcomes)) {
  z <- cr[cr$population == pops[i] & cr$outcome_label == outcomes[j], ]
  val <- z$hazard_ratio[1]
  ratio <- max(0, min(1, (val - 0.95) / 0.55))
  col <- colorRampPalette(c("#F2F2F2", "#F2C81C", "#780205"))(100)[max(1, round(ratio * 99) + 1)]
  rect(i - 0.45, j - 0.45, i + 0.45, j + 0.45, col = col, border = white, lwd = 2)
  text(i, j + 0.09, sprintf("%.2f", val), cex = 1.25, font = 2, col = ifelse(ratio > 0.73, white, black))
  text(i, j - 0.18, sprintf("95%% CI %.2f–%.2f", z$hr_ci_low[1], z$hr_ci_high[1]), cex = 0.72,
       col = ifelse(ratio > 0.73, white, black))
}
close_png()

# Figure 7: strict primary discrimination dumbbells.
perf <- rd("Table8_strict_primary_binary_performance.csv")
mods <- c("core_fpg", "enriched_fpg", "enriched_fpg_tyg_2011", "enriched_fpg_tyg_2015", "enriched_fpg_tyg_mean", "enriched_fpg_trajectory", "posthoc_no_renal_tyg_mean")
mlab <- c("Core + FPG", "Enriched + FPG", "+ Remote TyG", "+ Current TyG", "+ Mean TyG", "+ Joint pattern", "Post hoc no-renal + mean TyG")
a <- perf[perf$metric == "auc" & perf$model %in% mods, ]
a$model <- factor(a$model, levels = mods)
a <- a[order(a$validation, a$model), ]
wide <- data.frame(model = mods, label = mlab,
                   primary = sapply(mods, function(m) a$repeat_mean[a$validation == "primary" & a$model == m][1]),
                   community = sapply(mods, function(m) a$repeat_mean[a$validation == "community" & a$model == m][1]))
open_png("Figure07_Strict_Primary_AUC.png", 9.5, 6)
par(mar = c(4.5, 13.0, 3, 1.5), mgp = c(2.8, 0.8, 0))
plot(NA, xlim = c(0.63, 0.785), ylim = c(0.4, 7.6), axes = FALSE, xlab = "Mean repeated-CV AUC", ylab = "", main = "Individual and community-group validation")
axis(1, at = seq(0.63, 0.75, 0.02), labels = sprintf("%.2f", seq(0.63, 0.75, 0.02)))
axis(2, at = 1:7, labels = rev(wide$label)); box(col = midgrey)
for (i in 1:7) {
  yy <- 8 - i
  segments(wide$community[i], yy, wide$primary[i], yy, col = midgrey, lwd = 3)
  points(wide$primary[i], yy, pch = 21, bg = blue, col = black, cex = 1.7)
  points(wide$community[i], yy, pch = 22, bg = orange, col = black, cex = 1.5)
  text(0.782, yy, sprintf("%.4f / %.4f", wide$primary[i], wide$community[i]), adj = 1, cex = 0.75)
}
legend("bottomleft", legend = c("Individual CV", "Community-group CV"), pch = c(21, 22), pt.bg = c(blue, orange),
       col = black, bty = "n", cex = 0.85, text.col = black)
close_png()

# Figure 8: paired increments and complementary metrics.
inc <- rd("Table8_strict_primary_binary_increments.csv")
cmps <- c("enriched_minus_core", "remote_residual", "current_residual", "mean_residual", "trajectory_residual", "current_minus_remote")
clab <- c("Clinical enrichment", "Remote TyG residual", "Current TyG residual", "Mean TyG residual", "Joint-pattern residual", "Current minus remote")
d <- inc[inc$validation == "primary" & inc$metric == "delta_auc" & inc$comparison %in% cmps, ]
d <- d[match(cmps, d$comparison), ]
open_png("Figure08_Paired_Prediction_Increments.png", 10, 5.8)
layout(matrix(c(1, 2), 1, 2), widths = c(1.15, 0.85))
par(mar = c(5.0, 10.5, 3.5, 1), mgp = c(2.8, 0.8, 0))
plot(NA, xlim = c(-0.018, 0.135), ylim = c(0.4, 6.6), axes = FALSE, xlab = "Paired ΔAUC (95% community CI)", ylab = "", main = "Diverging discrimination increments")
axis(1); axis(2, at = 1:6, labels = rev(clab)); box(col = midgrey); abline(v = 0, lty = 2, col = black)
for (i in 1:6) {
  yy <- 7 - i
  bcol <- ifelse(i == 1, orange, ifelse(d$estimate[i] >= 0, teal, "#E73F62"))
  rect(0, yy - 0.26, d$estimate[i], yy + 0.26, col = bcol, border = black)
  segments(d$ci_low[i], yy, d$ci_high[i], yy, col = black, lwd = 1.1)
  text(d$estimate[i] + ifelse(d$estimate[i] >= 0, 0.003, -0.003), yy,
       sprintf("%.4f", d$estimate[i]), adj = ifelse(d$estimate[i] >= 0, 0, 1), cex = 0.76, col = black)
}
panel("A")
par(mar = c(5.0, 5.5, 3.5, 1), mgp = c(3.4, 0.8, 0))
nb <- inc[inc$validation == "primary" & inc$comparison %in% c("remote_residual", "current_residual", "mean_residual", "trajectory_residual") & inc$metric %in% c("continuous_nri", "idi"), ]
nb$x <- match(nb$comparison, c("remote_residual", "current_residual", "mean_residual", "trajectory_residual"))
nb$y <- ifelse(nb$metric == "continuous_nri", 2, 1)
plot(NA, xlim = c(0.5, 4.5), ylim = c(0.55, 2.45), axes = FALSE, xlab = "Two-measurement representation", ylab = "", main = "Reclassification bubble matrix")
axis(1, at = 1:4, labels = c("Remote", "Current", "Mean", "Pattern"), cex.axis = 0.78)
axis(2, at = c(1, 2), labels = c("IDI", "Continuous NRI")); box(col = midgrey)
abline(h = c(1, 2), col = lightgrey, lwd = 1)
for (i in seq_len(nrow(nb))) {
  bg <- ifelse(nb$estimate[i] >= 0, blue, "#E73F62")
  points(nb$x[i], nb$y[i], pch = 21, bg = bg, col = black, cex = 1.4 + 5 * sqrt(abs(nb$estimate[i])))
  text(nb$x[i], nb$y[i] + 0.18, sprintf("%.4f", nb$estimate[i]), cex = 0.7, col = black)
}
text(2.5, 0.61, "Bubble area is proportional to |estimate|", cex = 0.75, col = black)
panel("B")
close_png()

# Figure 9: calibration updating and IPCW discrimination.
recal <- rd("Table9_strict_primary_recalibration.csv")
r <- recal[recal$validation == "primary" & recal$model == "enriched_fpg_tyg_mean", ]
ipcw <- rd("Table8_strict_primary_time_dependent_ipcw.csv")
ip <- ipcw[ipcw$validation == "primary" & ipcw$horizon_years == 5 & ipcw$kind == "model_performance" & ipcw$metric == "ipcw_auc" & ipcw$comparison %in% c("core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean"), ]
ip <- ip[match(c("core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean"), ip$comparison), ]
open_png("Figure09_Calibration_and_IPCW.png", 9.5, 6.1)
par(mfrow = c(2, 2), mar = c(4.2, 6.2, 3, 1), mgp = c(2.8, 0.8, 0))
metrics <- list(list("calibration_slope", "Calibration slope", c(0.78, 1.01)),
                list("calibration_intercept", "Calibration intercept", c(-0.38, 0.02)),
                list("oe", "Observed / expected ratio", c(0.985, 1.015)))
for (k in seq_along(metrics)) {
  nm <- metrics[[k]][[1]]; lab <- metrics[[k]][[2]]; lim <- metrics[[k]][[3]]
  before <- r[[nm]][r$stage == "before"]; after <- r[[nm]][r$stage == "community_crossfit_recalibrated"]
  plot(NA, xlim = lim, ylim = c(0.7, 1.3), xlab = lab, ylab = "", main = lab, yaxt = "n")
  abline(v = ifelse(nm == "calibration_intercept", 0, 1), lty = 3, col = midgrey)
  arrows(before, 1, after, 1, length = 0.1, lwd = 2.2, col = blue)
  points(before, 1, pch = 21, bg = orange, cex = 1.8, col = black)
  points(after, 1, pch = 21, bg = teal, cex = 1.8, col = black)
  text(before, 1.15, sprintf("Before %.3f", before), cex = 0.78)
  text(after, 0.85, sprintf("After %.3f", after), cex = 0.78)
  panel(LETTERS[k])
}
plot(NA, xlim = c(0.60, 0.79), ylim = c(0.4, 3.6), axes = FALSE, xlab = "5-year IPCW cumulative/dynamic AUC", ylab = "", main = "Time-dependent discrimination")
axis(1); axis(2, at = 1:3, labels = rev(c("Core + FPG", "Enriched + FPG", "+ Mean TyG"))); box(col = midgrey)
for (i in 1:3) {
  yy <- 4 - i; ci_segments(ip$ci_low[i], ip$ci_high[i], yy, col = purple)
  points(ip$estimate[i], yy, pch = 21, bg = purple, col = black, cex = 1.5)
  text(ip$estimate[i], yy + 0.22, sprintf("%.4f", ip$estimate[i]), cex = 0.8)
}
panel("D")
close_png()

# Figure 10: decision curves and mean-TyG increment uncertainty.
dca <- rd("charls_primary_decision_curves_mean_oof.csv")
dcab <- rd("Table9_strict_primary_dca_bootstrap.csv")
open_png("Figure10_Decision_Curves.png", 10, 5.3)
par(mfrow = c(1, 2), mar = c(4.5, 4.6, 3, 1), mgp = c(2.8, 0.8, 0))
plot(NA, xlim = range(dca$threshold), ylim = c(-0.02, 0.10), xlab = "Risk threshold", ylab = "Net benefit", main = "Frozen out-of-fold decision curves")
mods <- c("treat_all", "core_fpg", "enriched_fpg", "enriched_fpg_tyg_mean", "treat_none")
cc <- c(midgrey, gold, blue, red, black)
for (i in seq_along(mods)) {
  z <- dca[dca$model == mods[i], ]
  lines(z$threshold, z$net_benefit, col = cc[i], lwd = ifelse(mods[i] == "enriched_fpg_tyg_mean", 2.7, 1.7),
        lty = ifelse(mods[i] == "treat_none", 2, 1))
}
legend("topright", legend = c("Treat all", "Core + FPG", "Enriched + FPG", "+ Mean TyG", "Treat none"),
       col = cc, lwd = 2, bty = "n", cex = 0.75)
panel("A")
z <- dcab[dcab$comparison == "mean_residual", ]
plot(NA, xlim = range(z$threshold), ylim = range(c(z$ci_low, z$ci_high, 0)), xlab = "Risk threshold", ylab = "Δ net benefit", main = "Mean-TyG residual net benefit")
polygon(c(z$threshold, rev(z$threshold)), c(z$ci_low, rev(z$ci_high)), col = "#D9CC97", border = NA)
lines(z$threshold, z$delta_net_benefit, col = blue, lwd = 2.4); abline(h = 0, lty = 2, col = black)
sig <- z$ci_low > 0 | z$ci_high < 0
points(z$threshold[sig], z$delta_net_benefit[sig], pch = 21, bg = red, col = black, cex = 1.1)
text(min(z$threshold), max(z$ci_high) * 0.9, "Red points: interval excludes zero", pos = 4, cex = 0.8)
panel("B")
close_png()

# Figure 11: components and clinical-block ablation.
comp_cmps <- c("logtg_mean_residual", "mean_components_residual", "two_logtg_residual", "four_components_residual", "posthoc_minus_frozen")
comp_lab <- c("Mean log-TG", "Averaged components", "Two log-TG values", "Four components", "Post hoc no-renal")
comp <- inc[inc$validation == "primary" & inc$metric == "delta_auc" & inc$comparison %in% comp_cmps, ]
comp <- comp[match(comp_cmps, comp$comparison), ]
abl <- rd("Table9_strict_primary_ablation.csv")
abl <- abl[match(c("hba1c", "lipids", "renal_uric_acid", "inflammation_hematology", "bp_pulse", "physical_psychological_function"), abl$block), ]
open_png("Figure11_Components_and_Ablation.png", 10, 5.8)
layout(matrix(c(1, 2), 1, 2), widths = c(1.0, 1.1))
par(mar = c(5.2, 5.0, 4.0, 1.2), mgp = c(3.2, 0.8, 0))
se <- (comp$ci_high - comp$ci_low) / (2 * 1.96)
precision <- 1 / se
xlim <- c(min(c(comp$ci_low, -0.013)), max(c(comp$ci_high, 0.030)))
plot(NA, xlim = xlim, ylim = c(0, max(precision) * 1.22), axes = FALSE,
     xlab = "Paired ΔAUC", ylab = "Precision (1 / SE)", main = "Component precision–effect funnel")
axis(1); axis(2); box(col = midgrey); abline(v = 0, lty = 2, col = black)
py <- seq(1, max(precision) * 1.15, length.out = 100)
lines(-1.96 / py, py, lty = 3, col = midgrey); lines(1.96 / py, py, lty = 3, col = midgrey)
for (i in 1:5) segments(comp$estimate[i], precision[i], 0.0135, precision[i], col = midgrey, lwd = 0.9)
points(comp$estimate, precision, pch = 21, bg = c(blue, teal, gold, purple, orange), col = black, cex = 1.8)
for (i in 1:5) text(0.014, precision[i], comp_lab[i], adj = 0, cex = 0.72, col = black)
mtext("Uncertainty display only; not a publication-bias test", side = 3, line = 0.25, adj = 1, cex = 0.72, col = black)
panel("A")
par(mar = c(5.2, 11.8, 4.0, 1.2), mgp = c(2.8, 0.8, 0))
alab <- c("HbA1c", "Lipids", "Renal / uric acid", "Inflammation / hematology", "Blood pressure / pulse", "Physical / psychological function")
plot(NA, xlim = c(-0.012, 0.070), ylim = c(0.4, 6.6), axes = FALSE, xlab = "Full minus ablated model ΔAUC", ylab = "", main = "Clinical-block diverging bars")
axis(1); axis(2, at = 1:6, labels = rev(alab)); box(col = midgrey); abline(v = 0, lty = 2, col = black)
for (i in 1:6) {
  yy <- 7 - i; col <- ifelse(abl$estimate[i] < 0, "#E73F62", teal)
  rect(0, yy - 0.27, abl$estimate[i], yy + 0.27, col = col, border = black)
  segments(abl$ci_low[i], yy, abl$ci_high[i], yy, col = black, lwd = 1.1)
  text(abl$estimate[i] + ifelse(abl$estimate[i] >= 0, 0.003, -0.003), yy,
       sprintf("%.4f", abl$estimate[i]), adj = ifelse(abl$estimate[i] >= 0, 0, 1), cex = 0.74, col = black)
}
panel("B")
close_png()

# Figure 12: temporal and cross-sectional transport.
temp <- rd("charls_temporal_transport_performance.csv")
temp <- temp[temp$application == "CHARLS_2015_to_2020_frozen" & temp$model %in% c("remote_tyg", "current_tyg", "mean_tyg"), ]
temp <- temp[match(c("remote_tyg", "current_tyg", "mean_tyg"), temp$model), ]
trans <- rd("charls_to_nhanes_transport_performance.csv")
trans <- trans[trans$dataset == "NHANES_frozen_weighted" & trans$model %in% c("base_fpg", "base_tyg", "clinical_fpg", "clinical_tyg", "clinical_fpg_tyg"), ]
trans <- trans[match(c("base_fpg", "base_tyg", "clinical_fpg", "clinical_tyg", "clinical_fpg_tyg"), trans$model), ]
open_png("Figure12_Temporal_and_NHANES_Transport.png", 10, 5.5)
par(mfrow = c(1, 2), mar = c(5.5, 4.6, 3, 1), mgp = c(2.8, 0.8, 0))
x <- 1:3
plot(x, temp$auc, type = "b", pch = 21, bg = blue, col = black, cex = 1.8, lwd = 2,
     xlim = c(0.7, 3.3), ylim = c(0.64, 0.68), axes = FALSE, xlab = "Exposure substitution at 2015 landmark", ylab = "Frozen AUC", main = "Temporal transport within CHARLS")
axis(1, at = x, labels = c("Remote TyG", "Current TyG", "Mean TyG")); axis(2); box(col = midgrey)
text(x, temp$auc + 0.0015, sprintf("%.4f", temp$auc), cex = 0.9, font = 2)
text(2, 0.642, "Current − remote ΔAUC = 0.0095\n95% CI −0.0070 to 0.0240", cex = 0.85)
panel("A")
b <- barplot(trans$auc, names.arg = c("Base\n+FPG", "Base\n+TyG", "Clinical\n+FPG", "Clinical\n+TyG", "Clinical\n+FPG+TyG"),
             col = c(gold, orange, lightblue, blue, purple), border = ink, ylim = c(0.78, 0.87),
             ylab = "Survey-weighted frozen AUC", main = "Cross-sectional transport to NHANES", xpd = FALSE)
text(b, trans$auc + 0.002, sprintf("%.4f", trans$auc), cex = 0.78, font = 2)
mtext("Truncated y-axis; clinical TyG − FPG ΔAUC = 0.0011 (95% CI 0.0004 to 0.0018)", side = 3, line = -0.6, adj = 1, cex = 0.64, col = black)
panel("B")
close_png()

# Graphical abstract PNG.
open_png("Graphical_Abstract.png", 11, 6.2)
par(mar = c(0.5, 0.5, 2.5, 0.5))
plot.new(); plot.window(c(0, 100), c(0, 100))
title("Two-Measurement TyG and Cardiometabolic Multimorbidity", cex.main = 1.35)
box2(17, 73, 28, 27, "TWO NATIONAL DATASETS\n\nNHANES: n = 11,181\nCHARLS strict: n = 2,423\nTyG measured in 2011 and 2015\nCMM: ≥2 of 4 diseases", lightblue, 0.95, 2)
box2(50, 73, 28, 27, "INTEGRATED ANALYSIS\n\nDose–response and incidence\nMultistate transitions\nCompeting mortality\nPaired prediction validation\nTemporal and cross-sectional transport", lightteal, 0.9, 2)
box2(83, 73, 28, 27, "EPIDEMIOLOGICAL SIGNAL\n\nNHANES OR per SD = 1.87\nCHARLS mean-TyG OR = 1.29\nStrict CMM cause-specific HR = 1.36\nIncreasing and stable-high patterns\nidentified higher CMM incidence", lightorange, 0.88, 2)
connect(31.5, 73, 35.5, 73); connect(64.5, 73, 68.5, 73)
rect(7, 23, 93, 47, col = ink, border = ink)
text(50, 41, "ENRICHED CLINICAL PREDICTION", col = white, font = 2, cex = 1.2)
text(50, 33, "Core + FPG AUC 0.6547  →  Enriched + FPG AUC 0.7374  →  + Mean TyG AUC 0.7410", col = white, cex = 1.0)
text(50, 27, "Clinical enrichment ΔAUC = 0.0835 (0.0501 to 0.1184)  |  Mean-TyG residual ΔAUC = 0.0034 (−0.0016 to 0.0080)", col = white, cex = 0.9)
text(50, 10, "TyG characterises metabolic risk and disease accumulation; clinical variables account for most of the prediction gain.", col = black, cex = 1.05, font = 2)
close_png()

# Editable draw.io documents generated from the same study content.
xml_escape <- function(x) {
  x <- gsub("&", "&amp;", x, fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  x <- gsub(">", "&gt;", x, fixed = TRUE)
  x <- gsub('"', "&quot;", x, fixed = TRUE)
  gsub("\n", "&lt;br&gt;", x, fixed = TRUE)
}
make_drawio <- function(file, name, nodes, edges, width = 1400, height = 850) {
  cells <- c('<mxCell id="0"/>', '<mxCell id="1" parent="0"/>')
  for (n in nodes) {
    style <- paste0("rounded=1;whiteSpace=wrap;html=1;arcSize=12;fillColor=", n$fill,
                    ";strokeColor=#3E5B85;fontColor=#000000;fontFamily=Arial;fontSize=15;align=center;verticalAlign=middle;spacing=8;")
    cells <- c(cells, paste0('<mxCell id="', n$id, '" value="', xml_escape(n$label), '" style="', style,
                             '" vertex="1" parent="1"><mxGeometry x="', n$x, '" y="', n$y,
                             '" width="', n$w, '" height="', n$h, '" as="geometry"/></mxCell>'))
  }
  for (e in edges) {
    cells <- c(cells, paste0('<mxCell id="', e[[1]], '" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#000000;fontColor=#000000;endArrow=block;endFill=1;" edge="1" parent="1" source="', e[[2]], '" target="', e[[3]], '"><mxGeometry relative="1" as="geometry"/></mxCell>'))
  }
  txt <- paste0('<mxfile host="app.diagrams.net" modified="2026-12-19T00:00:00.000Z" agent="Kimi" version="24.7.17" type="device"><diagram id="tyg-cmm-v3" name="', xml_escape(name), '"><mxGraphModel dx="', width, '" dy="', height, '" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1169" pageHeight="826" math="0" shadow="0"><root>', paste(cells, collapse = ""), '</root></mxGraphModel></diagram></mxfile>')
  writeLines(txt, file, useBytes = TRUE)
}
N <- function(id, x, y, w, h, label, fill = "#D9CC97") list(id=id,x=x,y=y,w=w,h=h,label=label,fill=fill)
flow_nodes <- list(
  N("n1",40,40,300,110,"NHANES 2005–2010, 2015–2018\nCross-sectional fasting subsample\nn = 11,181; CMM = 1,556"),
  N("n2",450,40,390,110,"CHARLS 2011–2020\nFasting TyG in 2011 and 2015\nRepeated disease states and mortality","#CAE462"),
  N("n3",40,215,300,100,"Survey-weighted association\nRCS, quartiles and disease count"),
  N("n4",405,215,290,100,"Two-measurement exposure\nRemote | Current | Mean\nChange | Joint patterns","#CAE462"),
  N("n5",760,215,300,100,"CMM states\n0 | 1 | CMM | Death\nInterval follow-up","#CAE462"),
  N("n6",40,390,290,105,"Longitudinal association\nLandmark logistic models\n20 multiple imputations","#E29099"),
  N("n7",405,390,290,105,"Disease progression\nMultistate, cause-specific and\nFine–Gray models","#E29099"),
  N("n8",770,390,290,105,"Strict prediction landmark\nn = 2,423; events = 237\n360 communities","#E29099"),
  N("n9",75,570,410,110,"Leakage-resistant internal validation\n20 × 10-fold individual CV | 20 × 5-fold community CV\nTraining-fold imputation and paired comparisons","#A7BB81"),
  N("n10",600,570,430,110,"Performance and transport\nAUC | Brier | Calibration | NRI | IDI | Net benefit\nIPCW | Temporal and cross-sectional transport","#A7BB81"),
  N("n11",150,745,790,90,"Association + transitions + incremental prediction\nClinical enrichment ΔAUC = 0.0835 | Mean-TyG residual ΔAUC = 0.0034 (95% CI −0.0016 to 0.0080)","#FFFFFF"))
flow_edges <- list(c("e1","n1","n3"),c("e2","n2","n4"),c("e3","n2","n5"),c("e4","n4","n6"),c("e5","n4","n7"),c("e6","n4","n8"),c("e7","n5","n7"),c("e8","n8","n9"),c("e9","n7","n10"),c("e10","n9","n11"),c("e11","n10","n11"))
make_drawio(file.path(deliv,"Figure01_Technical_Route.drawio"),"Technical Route",flow_nodes,flow_edges)
ga_nodes <- list(
  N("g1",30,50,300,270,"TWO NATIONAL DATASETS\n\nNHANES: n = 11,181\nCHARLS strict: n = 2,423\nTyG measured in 2011 and 2015\nCMM: ≥2 of 4 diseases"),
  N("g2",410,50,300,270,"INTEGRATED ANALYSIS\n\nDose–response and incidence\nMultistate transitions\nCompeting mortality\nPaired prediction validation\nTemporal and cross-sectional transport","#CAE462"),
  N("g3",790,50,330,270,"EPIDEMIOLOGICAL SIGNAL\n\nNHANES OR per SD = 1.87\nCHARLS mean-TyG OR = 1.29\nStrict CMM cause-specific HR = 1.36\nIncreasing and stable-high patterns\nidentified higher CMM incidence","#E29099"),
  N("g4",160,420,830,160,"ENRICHED CLINICAL PREDICTION\nCore + FPG AUC 0.6547 → Enriched + FPG AUC 0.7374 → + Mean TyG AUC 0.7410\nClinical enrichment ΔAUC = 0.0835 | Mean-TyG residual ΔAUC = 0.0034","#FFFFFF"),
  N("g5",160,660,830,90,"TyG characterises metabolic risk and disease accumulation; clinical variables account for most of the prediction gain.","#A7BB81"))
ga_edges <- list(c("ge1","g1","g2"),c("ge2","g2","g3"),c("ge3","g1","g4"),c("ge4","g2","g4"),c("ge5","g3","g4"),c("ge6","g4","g5"))
make_drawio(file.path(deliv,"Graphical_Abstract.drawio"),"Graphical Abstract",ga_nodes,ga_edges)

manifest <- data.frame(file = list.files(out, pattern = "\\.png$", full.names = FALSE))
manifest$bytes <- file.size(file.path(out, manifest$file))
write.csv(manifest, file.path(root,"output_v3","figure_manifest.csv"), row.names = FALSE)
cat(paste0('{"main_figures":', length(grep("^Figure", manifest$file)), ',"graphical_abstract":true,"drawio_files":2,"actual_engine":"R","r_version":"', R.version.string, '","text_colors":["#000000","#FFFFFF"]}'), "\n")
