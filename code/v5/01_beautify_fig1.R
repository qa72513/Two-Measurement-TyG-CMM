args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript 01_beautify_fig1.R PROJECT_ROOT")
root <- normalizePath(args[1], winslash = "/", mustWork = TRUE)
out <- file.path(root, "output_v5", "figures")
deliv <- file.path(root, "delivery_v5")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
dir.create(deliv, recursive = TRUE, showWarnings = FALSE)

black <- "#000000"; white <- "#FFFFFF"; ink <- "#3E5B85"
yellow <- "#F8E288"; green <- "#CAE462"; rose <- "#E29099"
olive <- "#A7BB81"; pale <- "#F5F5F5"; grey <- "#D9CC97"

png(file.path(out, "Figure01_Technical_Route.png"), width = 10, height = 7,
    units = "in", res = 300, type = "cairo", bg = white)
par(mar = c(0.3, 0.3, 0.3, 0.3), family = "sans", col = black,
    fg = black, col.axis = black, col.lab = black, col.main = black)
plot.new(); plot.window(xlim = c(0, 100), ylim = c(0, 100))

card <- function(x, y, w, h, label, fill, border = ink, cex = 0.86,
                 font = 1, accent = NULL) {
  rect(x - w/2, y - h/2, x + w/2, y + h/2, col = fill, border = border, lwd = 1.15)
  if (!is.null(accent)) {
    rect(x - w/2, y + h/2 - 1.2, x + w/2, y + h/2, col = accent, border = NA)
  }
  text(x, y - 0.2, label, cex = cex, col = black, font = font)
}
arrow_down <- function(x, y0, y1) {
  arrows(x, y0, x, y1, length = 0.075, lwd = 1.35, col = black)
}
stage <- function(y, number, label) {
  points(5.2, y, pch = 21, bg = ink, col = ink, cex = 1.55)
  text(5.2, y, number, col = white, cex = 0.68, font = 2)
  text(8.2, y, label, adj = 0, cex = 0.67, font = 2, col = ink)
}

text(50, 97.3, "Two-measurement TyG study design", cex = 1.42, font = 2)
text(50, 93.7, "Complementary epidemiology, disease progression and enriched clinical prediction",
     cex = 0.82, col = ink)
segments(16, 91.2, 97, 91.2, col = grey, lwd = 1.1)

# 01 | Data sources
stage(83.2, "01", "DATA")
card(33, 83.2, 31, 13.2,
     "NHANES | 2005–2010, 2015–2018\nCross-sectional fasting subsample\nn = 11,181  •  CMM = 1,556",
     yellow, cex = 0.87, font = 2, accent = "#F2C81C")
card(76, 83.2, 39, 13.2,
     "CHARLS | 2011–2020\nFasting TyG in 2011 and 2015\nRepeated disease states and mortality",
     green, cex = 0.89, font = 2, accent = "#0E8B88")
arrow_down(30, 76.5, 72.9)
arrow_down(60, 76.5, 72.9)
arrow_down(81, 76.5, 72.9)

# 02 | Three clearly separated analytic tracks
stage(65.3, "02", "TRACKS")
card(20, 65.3, 25, 14.2,
     "Cross-sectional association\nSurvey-weighted logistic model\nRCS • quartiles • disease count",
     yellow, cex = 0.79, accent = "#F2C81C")
card(50, 65.3, 27, 14.2,
     "Repeated-measurement epidemiology\nRemote • current • mean • change\nJoint patterns • 20 imputations",
     rose, cex = 0.78, accent = "#AA3844")
card(81, 65.3, 29, 14.2,
     "Strict disease-free prediction\nn = 2,423  •  events = 237\n360 communities",
     rose, cex = 0.83, accent = "#AA3844")
arrow_down(20, 58.1, 54.2)
arrow_down(50, 58.1, 54.2)
arrow_down(81, 58.1, 54.2)

# 03 | Estimands and model architecture
stage(46.5, "03", "MODELS")
card(20, 46.5, 25, 14.2,
     "Prevalent CMM\nDose–response and robustness\nCross-sectional estimand",
     pale, border = grey, cex = 0.81)
card(50, 46.5, 27, 14.2,
     "Disease progression\nDiscrete-wave multistate models\nCause-specific Cox • Fine–Gray",
     pale, border = grey, cex = 0.79)
card(81, 46.5, 29, 14.2,
     "Frozen ridge logistic regression\nCore + FPG vs enriched + FPG\nResidual two-measurement TyG",
     pale, border = grey, cex = 0.79)
arrow_down(81, 39.3, 35.2)

# 04 | Validation and performance, without crossed arrows
stage(27.4, "04", "VALIDATION")
card(42, 27.4, 48, 14.4,
     "Leakage-resistant internal validation\n20 × 10-fold individual CV  |  20 × 5-fold community CV\nTraining-fold imputation • identical splits • paired contrasts",
     olive, cex = 0.79, accent = "#3E5B85")
card(81, 27.4, 29, 14.4,
     "Performance and transport\nAUC • Brier • calibration • NRI • IDI\nNet benefit • IPCW • temporal • NHANES",
     olive, cex = 0.76, accent = "#3E5B85")
arrows(81, 35.2, 81, 34.7, length = 0.06, lwd = 1.35, col = black)
arrows(81, 35.2, 42, 35.2, length = 0, lwd = 1.35, col = black)
arrow_down(42, 35.2, 34.7)
arrow_down(42, 20.1, 16.1)
arrow_down(81, 20.1, 16.1)

# 05 | Integrated interpretation
stage(10.2, "05", "SYNTHESIS")
rect(16, 3.8, 96, 16.1, col = ink, border = ink)
text(56, 12.2, "Integrated interpretation",
     col = white, cex = 0.98, font = 2)
text(56, 8.9, "Association  +  transition pathways  +  incremental prediction",
     col = white, cex = 0.86)
text(56, 5.9,
     "Clinical enrichment ΔAUC = 0.0835  |  Mean-TyG residual ΔAUC = 0.0034 (95% CI −0.0016 to 0.0080)",
     col = white, cex = 0.77, font = 2)

invisible(dev.off())
file.copy(file.path(out, "Figure01_Technical_Route.png"),
          file.path(deliv, "Figure01_Technical_Route.png"), overwrite = TRUE)
