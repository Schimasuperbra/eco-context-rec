#!/usr/bin/env Rscript
# Clean species by cell observations in chunks using CoordinateCleaner.
# Zizka et al. (2019), Methods in Ecology and Evolution.

suppressMessages({ library(CoordinateCleaner); library(readr) })

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript clean_gbif.R <in_csv> <out_csv>")
in_csv <- args[1]; out_csv <- args[2]
CHUNK <- 2000000L

d <- readr::read_csv(in_csv, show_col_types = FALSE)
if (!all(c("species", "lon", "lat") %in% names(d)))
  stop("Input missing species/lon/lat columns")
message(sprintf("[R] Read %d (species,cell) points, processing in %d chunks",
                nrow(d), ceiling(nrow(d) / CHUNK)))

n_total <- nrow(d)
n_chunks <- ceiling(n_total / CHUNK)
results <- vector("list", n_chunks)

`%||%` <- function(a, b) if (is.null(a)) b else a

# Accumulate per-test flag counts
drop_stats <- list()

for (i in seq_len(n_chunks)) {
  start_row <- (i - 1L) * CHUNK + 1L
  end_row   <- min(i * CHUNK, n_total)
  chunk     <- d[start_row:end_row, ]
  message(sprintf("[R] chunk %d/%d: rows %d-%d (%d rows)",
                  i, n_chunks, start_row, end_row, nrow(chunk)))

  # Only centroids/capitals/institutions — NO seas (rnaturalearth compat issue)
  # seas + outliers are handled in Python
  fl <- tryCatch(
    clean_coordinates(
      x        = chunk,
      lon      = "lon",
      lat      = "lat",
      species  = "species",
      tests    = c("centroids", "capitals", "institutions"),
      centroids_rad   = 1000,
      capitals_rad    = 10000,
      inst_rad        = 100,
      value    = "spatialvalid"
    ),
    error = function(e) {
      stop(sprintf("CoordinateCleaner failed in chunk %d: %s", i, conditionMessage(e)))
    }
  )

  if (!is.data.frame(fl) || !".summary" %in% names(fl))
    stop("CoordinateCleaner did not return its spatialvalid data frame")
  passed <- fl$.summary
  if (length(passed) != nrow(chunk) || anyNA(passed))
    stop("Invalid CoordinateCleaner pass flags")
  results[[i]] <- chunk[passed, ]

  for (col in grep("^\\.", names(fl), value = TRUE)) {
    if (col == ".summary") next
    n_flag <- sum(!fl[[col]], na.rm = TRUE)
    if (n_flag > 0) {
      drop_stats[[col]] <- (drop_stats[[col]] %||% 0L) + n_flag
    }
  }
  n_dropped <- sum(!passed)
  message(sprintf("  chunk %d: %d/%d passed (dropped %d)",
                  i, sum(passed), nrow(chunk), n_dropped))
  gc()
}

clean <- do.call(rbind, results)

message("\n[R] === Summary ===")
if (length(drop_stats) > 0) {
  for (nm in names(drop_stats)) {
    message(sprintf("    %-15s flagged %d", nm, drop_stats[[nm]]))
  }
} else {
  message("    No records flagged by any test")
}
message(sprintf("[R] Total: %d -> %d (removed %d)", n_total, nrow(clean), n_total - nrow(clean)))

readr::write_csv(clean, out_csv)
message(sprintf("[R] Clean points -> %s", out_csv))
message("[R] Note: seas + outliers are handled in Python (load_gbif)")
