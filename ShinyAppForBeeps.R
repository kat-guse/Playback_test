library(shiny)
library(tuneR)
library(seewave)
library(dplyr)

# ---------------------------------------------------------
# 1. File Paths
# ---------------------------------------------------------
SUMMARY_CSV <- "/Users/katrine/Desktop/2025_PLAYBACKS_copy2.csv"
DETECTED_CSV <- "/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/detected_individual_beeps2.csv"
SYNCED_DIR   <- "/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Synced_Files"
OUT_CSV      <- "/Volumes/BUworkspace/BayneLabWorkSpace/Katrine_workspace/AudioMothSync/Playback_Analysis/manual_beep_timestamps.csv"

CLIP_DIR <- file.path(tempdir(), "shiny_beep_clips")
dir.create(CLIP_DIR, showWarnings = FALSE, recursive = TRUE)
addResourcePath("beepclips", CLIP_DIR)

# Back-up on launch 
if (file.exists(OUT_CSV)) {
  file.copy(OUT_CSV, sub("\\.csv$", format(Sys.time(), "_backup_%Y%m%d_%H%M%S.csv"), OUT_CSV))
}

# Fast, NA-safe batch path resolver (indexes grid folders once instead of repeated scans)
resolve_all_wav_paths <- function(meta_df, base_dir) {
  n <- nrow(meta_df)
  resolved <- rep(NA_character_, n)
  grid_cache <- new.env(parent = emptyenv())
  
  for (i in seq_len(n)) {
    grid     <- trimws(as.character(meta_df$grid[i]))
    host_aru <- trimws(as.character(meta_df$host_ARU[i]))
    fname    <- trimws(as.character(meta_df$filenames[i]))
    
    if (is.na(grid) || !nzchar(grid) || grid == "NA" ||
        is.na(fname) || !nzchar(fname) || fname == "NA") {
      next
    }
    
    base_nm <- sub("\\.[Ww][Aa][Vv]$", "", fname)
    
    # 1. Direct path check (instant)
    if (!is.na(host_aru) && nzchar(host_aru) && host_aru != "NA") {
      p_upper <- file.path(base_dir, paste0(grid, "-Sync2"), paste0(grid, "-", host_aru), paste0(base_nm, ".WAV"))
      if (file.exists(p_upper)) {
        resolved[i] <- p_upper
        next
      }
      p_lower <- file.path(base_dir, paste0(grid, "-Sync2"), paste0(grid, "-", host_aru), paste0(base_nm, ".wav"))
      if (file.exists(p_lower)) {
        resolved[i] <- p_lower
        next
      }
    }
    
    # 2. Cached fallback lookup per grid folder (handles extra hyphens like D-4)
    grid_dir <- file.path(base_dir, paste0(grid, "-Sync2"))
    if (dir.exists(grid_dir)) {
      if (!exists(grid, envir = grid_cache)) {
        all_wavs <- list.files(grid_dir, pattern = "\\.[Ww][Aa][Vv]$", recursive = TRUE, full.names = TRUE)
        keys <- sub("\\.[Ww][Aa][Vv]$", "", basename(all_wavs))
        assign(grid, setNames(all_wavs, keys), envir = grid_cache)
      }
      lookup <- get(grid, envir = grid_cache)
      if (base_nm %in% names(lookup)) {
        resolved[i] <- unname(lookup[[base_nm]])
      }
    }
  }
  resolved
}

standardize_logs <- function(df) {
  if (nrow(df) == 0) {
    return(data.frame(
      row_id = integer(),
      grid = character(),
      host_ARU = character(),
      track = character(),
      filename = character(),
      beep_num = integer(),
      beep_start_s = numeric(),
      clicked_freq_kHz = numeric(),
      stringsAsFactors = FALSE
    ))
  }
  df %>%
    mutate(
      row_id = as.integer(row_id),
      grid = as.character(grid),
      host_ARU = as.character(host_ARU),
      track = as.character(track),
      filename = as.character(filename),
      beep_num = as.integer(beep_num),
      beep_start_s = as.numeric(beep_start_s),
      clicked_freq_kHz = as.numeric(clicked_freq_kHz)
    )
}

# ---------------------------------------------------------
# 2. User Interface
# ---------------------------------------------------------
ui <- fluidPage(
  tags$head(tags$style(HTML("
    .well { padding: 12px; }
    .btn-row { margin-top: 6px; margin-bottom: 10px; }
    .cand-box { background: #eef6fc; border: 1px solid #b8daff; padding: 8px; border-radius: 4px; margin-bottom: 10px; }
    .audio-box { background: #f8f9fa; border: 1px solid #dee2e6; padding: 8px 12px; border-radius: 4px; margin-top: 8px; display: flex; align-items: center; gap: 15px; }
  "))),
  titlePanel("Fast Spectrogram Beep Reviewer & Logger"),
  
  sidebarLayout(
    sidebarPanel(
      width = 3,
      selectInput("valid_idx", "Select Available Recording:", choices = c("Loading files..." = "")),
      div(class = "btn-row",
          actionButton("prev_file", "← Prev File", width = "48%"),
          actionButton("next_file", "Next File →", width = "48%")
      ),
      verbatimTextOutput("file_status"),
      hr(),
      
      # Pre-detected Beep Navigation (from detected_individual_beeps.csv)
      div(class = "cand-box",
          strong("Detected Beeps (from CSV)"),
          div(class = "btn-row",
              actionButton("prev_beep", "← Prev Beep", width = "48%"),
              actionButton("next_beep", "Next Beep →", width = "48%")
          ),
          textOutput("cand_status"),
          div(style = "margin-top: 6px;",
              actionButton("accept_cand", "Log Selected Beep Start", class = "btn-success", width = "100%")
          )
      ),
      
      # Instant In-Memory Time Navigation & Zoom
      numericInput("center_s", "Center Time in File (seconds):", value = 0, min = 0, max = 3600, step = 0.5),
      div(class = "btn-row",
          actionButton("step_back_10", "-10s", width = "23%"),
          actionButton("step_back_1",  "-1s",  width = "23%"),
          actionButton("step_fwd_1",   "+1s",  width = "23%"),
          actionButton("step_fwd_10",  "+10s", width = "23%")
      ),
      selectInput("zoom_span", "Zoom & Playback Window:",
                  choices = c("30 sec" = 30,
                              "10 sec" = 10,
                              "5 sec (Close)" = 5,
                              "2 sec (Ultra-Zoom)" = 2),
                  selected = 5),
      
      # Spectrogram Controls
      sliderInput("freq_range", "Frequency Zoom (kHz):", min = 0, max = 24, value = c(0, 12), step = 0.5),
      sliderInput("db_range", "Spectrogram Contrast (dB):", min = -110, max = 0, value = c(-75, -10), step = 5),
      selectInput("wl", "FFT Window:",
                  choices = c("512 (Sharper Time)" = 512,
                              "1024 (Balanced)"    = 1024,
                              "2048 (Sharper Freq)"= 2048),
                  selected = 1024),
      
      hr(),
      actionButton("undo_click", "Undo Last Log", class = "btn-warning", width = "48%"),
      actionButton("clear_file", "Clear This File", class = "btn-danger", width = "48%")
    ),
    
    mainPanel(
      width = 9,
      helpText("Click directly on the left edge (onset) of any beep on the spectrogram—or click 'Log Selected Beep Start'—to record its exact timestamp."),
      plotOutput("spec_plot", height = "450px", click = "spec_click"),
      
      div(class = "audio-box",
          strong("Listen to Zoomed Window:"),
          uiOutput("audio_player_ui"),
          checkboxInput("norm_audio", "Boost Volume (Normalize)", value = TRUE)
      ),
      
      hr(),
      fluidRow(
        column(6,
               h4("Logged Beeps for Current File"),
               tableOutput("current_beeps_tbl")
        ),
        column(6,
               h4("Summary Across All Logged Files"),
               tableOutput("summary_logged_tbl"),
               downloadButton("download_all", "Download All Logged Beeps (.csv)")
        )
      )
    )
  )
)

# ---------------------------------------------------------
# 3. Server Logic
# ---------------------------------------------------------
server <- function(input, output, session) {
  
  # Load metadata & filter to ONLY existing WAV files
  startup_data <- reactive({
    if (!file.exists(SUMMARY_CSV)) {
      return(list(valid = data.frame(), total_rows = 0, err = paste("Cannot find CSV:", SUMMARY_CSV)))
    }
    meta <- read.csv(SUMMARY_CSV, stringsAsFactors = FALSE)
    meta$orig_row_id <- seq_len(nrow(meta))
    meta$wav_path <- resolve_all_wav_paths(meta, SYNCED_DIR)
    
    valid <- meta[!is.na(meta$wav_path) & file.exists(meta$wav_path), , drop = FALSE]
    rownames(valid) <- NULL
    list(valid = valid, total_rows = nrow(meta), err = NULL)
  })
  
  detected_df <- reactive({
    if (file.exists(DETECTED_CSV)) {
      df <- read.csv(DETECTED_CSV, stringsAsFactors = FALSE)
      if (nrow(df) > 0 && "filename" %in% names(df)) {
        df$clean_fname <- sub("\\.[Ww][Aa][Vv]$", "", trimws(as.character(df$filename)))
        return(df)
      }
    }
    data.frame(clean_fname = character(), beep_start_s = numeric(), stringsAsFactors = FALSE)
  })
  
  # Populate dropdown immediately once startup scan completes
  observe({
    sd <- startup_data()
    if (!is.null(sd$err)) {
      updateSelectInput(session, "valid_idx", choices = setNames("", sd$err))
      return()
    }
    meta <- sd$valid
    if (nrow(meta) == 0) {
      updateSelectInput(session, "valid_idx", choices = setNames("", "No WAV files found on disk"))
      return()
    }
    
    det <- detected_df()
    clean_names <- sub("\\.[Ww][Aa][Vv]$", "", trimws(as.character(meta$filenames)))
    beep_counts <- vapply(clean_names, function(nm) sum(det$clean_fname == nm, na.rm = TRUE), integer(1))
    
    labels <- paste0("Row ", meta$orig_row_id, " | ", meta$filenames,
                     " (Track ", meta$track, " | ", beep_counts, " beeps)")
    choices <- setNames(as.character(seq_len(nrow(meta))), labels)
    updateSelectInput(session, "valid_idx", choices = choices, selected = "1")
  })
  
  rv <- reactiveValues(
    logs = if (file.exists(OUT_CSV)) {
      standardize_logs(read.csv(OUT_CSV, stringsAsFactors = FALSE))
    } else {
      standardize_logs(data.frame())
    },
    candidates = numeric(0),
    cand_idx = 0L
  )
  
  save_logs <- function(df) {
    tryCatch({
      dir.create(dirname(OUT_CSV), showWarnings = FALSE, recursive = TRUE)
      write.csv(df, OUT_CSV, row.names = FALSE)
    }, error = function(e) {
      showNotification(paste("Auto-save warning:", e$message), type = "warning", duration = 4)
    })
  }
  
  # Prev / Next File navigation
  observeEvent(input$prev_file, {
    curr <- suppressWarnings(as.integer(input$valid_idx))
    if (!is.na(curr) && curr > 1) {
      updateSelectInput(session, "valid_idx", selected = as.character(curr - 1))
    }
  })
  observeEvent(input$next_file, {
    curr <- suppressWarnings(as.integer(input$valid_idx))
    max_n <- nrow(startup_data()$valid)
    if (!is.na(curr) && curr < max_n) {
      updateSelectInput(session, "valid_idx", selected = as.character(curr + 1))
    }
  })
  
  # Preload selected WAV file into memory + load its pre-detected beeps
  preloaded_file <- reactive({
    v_idx <- suppressWarnings(as.integer(input$valid_idx))
    req(!is.na(v_idx), v_idx >= 1)
    meta <- startup_data()$valid
    req(v_idx <= nrow(meta))
    row <- meta[v_idx, ]
    
    withProgress(message = paste("Preloading", row$filenames, "..."), value = 0.5, {
      wav <- tryCatch({
        w <- readWave(row$wav_path)
        if (w@stereo) w <- mono(w, "left")
        w
      }, error = function(e) {
        showNotification(paste("Failed to read WAV:", e$message), type = "error", duration = 6)
        NULL
      })
      req(!is.null(wav))
      
      fs  <- wav@samp.rate
      dur <- length(wav@left) / fs
      
      clean_nm <- sub("\\.[Ww][Aa][Vv]$", "", trimws(as.character(row$filenames)))
      det_sub  <- detected_df() %>%
        filter(clean_fname == clean_nm) %>%
        arrange(beep_start_s)
      
      cands <- round(as.numeric(det_sub$beep_start_s), 3)
      cands <- cands[!is.na(cands)]
      
      list(row = row, wav = wav, fs = fs, max_dur = dur, cands = cands)
    })
  })
  
  # Sync candidate state & center_s whenever a new file finishes preloading
  observeEvent(preloaded_file(), {
    pf <- preloaded_file()
    rv$candidates <- pf$cands
    if (length(pf$cands) > 0) {
      rv$cand_idx <- 1L
      start_center <- pf$cands[1]
    } else {
      rv$cand_idx <- 0L
      start_center <- min(10, pf$max_dur / 2)
    }
    updateNumericInput(session, "center_s", max = ceiling(pf$max_dur), value = round(start_center, 2))
  })
  
  output$file_status <- renderText({
    sd <- startup_data()
    if (!is.null(sd$err)) return(sd$err)
    pf <- preloaded_file()
    mins <- floor(pf$max_dur / 60)
    secs <- round(pf$max_dur %% 60, 1)
    paste0("Found ", nrow(sd$valid), " / ", sd$total_rows, " WAV files\n",
           "Track: ", pf$row$track, " | Field Start: ", pf$row$start_time, "\n",
           "Length: ", round(pf$max_dur, 1), "s (", mins, "m ", secs, "s)")
  })
  
  # Step to Previous / Next Detected Beep
  observeEvent(input$prev_beep, {
    req(length(rv$candidates) > 0)
    if (rv$cand_idx > 1L) {
      rv$cand_idx <- rv$cand_idx - 1L
      updateNumericInput(session, "center_s", value = rv$candidates[rv$cand_idx])
    }
  })
  observeEvent(input$next_beep, {
    req(length(rv$candidates) > 0)
    if (rv$cand_idx < length(rv$candidates)) {
      rv$cand_idx <- rv$cand_idx + 1L
      updateNumericInput(session, "center_s", value = rv$candidates[rv$cand_idx])
    }
  })
  
  # Time stepping buttons
  observeEvent(input$step_back_10, { updateNumericInput(session, "center_s", value = max(0, input$center_s - 10)) })
  observeEvent(input$step_back_1,  { updateNumericInput(session, "center_s", value = max(0, input$center_s - 1)) })
  observeEvent(input$step_fwd_1,   { updateNumericInput(session, "center_s", value = input$center_s + 1) })
  observeEvent(input$step_fwd_10,  { updateNumericInput(session, "center_s", value = input$center_s + 10) })
  
  output$cand_status <- renderText({
    if (length(rv$candidates) == 0) {
      "0 beeps in CSV for this file."
    } else {
      paste0("Beep ", rv$cand_idx, " of ", length(rv$candidates),
             " (Start: ", rv$candidates[rv$cand_idx], "s)")
    }
  })
  
  # Slice preloaded in-memory Wave object for current zoom window
  zoomed_clip <- reactive({
    pf <- preloaded_file()
    req(!is.na(input$center_s))
    
    half_span <- as.numeric(input$zoom_span) / 2
    t_start <- max(0, input$center_s - half_span)
    t_end   <- min(pf$max_dur, input$center_s + half_span)
    req(t_end > t_start + 0.1)
    
    clip <- extractWave(pf$wav, from = t_start, to = t_end, xunit = "time")
    list(clip = clip, t_start = t_start, t_end = t_end, fs = pf$fs)
  })
  
  # Render HTML5 Audio Player for the zoomed clip
  output$audio_player_ui <- renderUI({
    zc <- zoomed_clip()
    clip_to_play <- zc$clip
    
    if (isTRUE(input$norm_audio) && max(abs(clip_to_play@left)) > 0) {
      clip_to_play <- normalize(clip_to_play, unit = "16", center = TRUE)
    }
    
    unlink(list.files(CLIP_DIR, full.names = TRUE))
    clip_fname <- paste0("clip_", format(Sys.time(), "%H%M%S"), "_", sample(1000:9999, 1), ".wav")
    writeWave(clip_to_play, file.path(CLIP_DIR, clip_fname))
    
    tags$audio(
      src = paste0("beepclips/", clip_fname),
      type = "audio/wav",
      controls = TRUE,
      style = "height: 36px; width: 380px;"
    )
  })
  
  # Compute STFT on the zoomed slice
  spec_data <- reactive({
    zc <- zoomed_clip()
    wl <- min(as.integer(input$wl), floor(length(zc$clip@left) / 2))
    sp <- spectro(zc$clip, f = zc$fs, wl = wl, ovlp = 80, plot = FALSE)
    list(
      time_abs = sp$time + zc$t_start,
      freq_khz = sp$freq,
      amp      = sp$amp,
      t_start  = zc$t_start,
      t_end    = zc$t_end
    )
  })
  
  # Render Spectrogram
  output$spec_plot <- renderPlot({
    sp <- spec_data()
    pf <- preloaded_file()
    
    f_idx <- which(sp$freq_khz >= input$freq_range[1] & sp$freq_khz <= input$freq_range[2])
    req(length(f_idx) > 1)
    
    z_mat <- t(sp$amp[f_idx, , drop = FALSE])
    z_mat[z_mat < input$db_range[1]] <- input$db_range[1]
    z_mat[z_mat > input$db_range[2]] <- input$db_range[2]
    
    par(mar = c(4.5, 4.5, 2.5, 1.5))
    image(
      x = sp$time_abs,
      y = sp$freq_khz[f_idx],
      z = z_mat,
      zlim = input$db_range,
      col = hcl.colors(128, "Inferno"),
      xlab = "Exact Time in WAV File (seconds)",
      ylab = "Frequency (kHz)",
      main = paste0(pf$row$filenames, "  [", round(sp$t_start, 2), "s – ", round(sp$t_end, 2), "s]")
    )
    
    # Cyan dotted lines for pre-detected candidate beep onsets from CSV
    if (length(rv$candidates) > 0) {
      abline(v = rv$candidates, col = "cyan", lwd = 1.5, lty = 3)
    }
    
    # Bright green dashed lines for logged annotations
    file_beeps <- rv$logs %>% filter(filename == as.character(pf$row$filenames))
    if (nrow(file_beeps) > 0) {
      abline(v = file_beeps$beep_start_s, col = "#00FF66", lwd = 2.2, lty = 2)
      text(
        x = file_beeps$beep_start_s,
        y = input$freq_range[2] - 0.06 * diff(input$freq_range),
        labels = paste0("B", file_beeps$beep_num, " (", file_beeps$beep_start_s, "s)"),
        col = "#00FF66", pos = 4, font = 2, cex = 0.95
      )
    }
  })
  
  add_beep_entry <- function(pf, time_s, freq_khz = NA_real_) {
    new_entry <- standardize_logs(data.frame(
      row_id = pf$row$orig_row_id,
      grid = pf$row$grid,
      host_ARU = pf$row$host_ARU,
      track = pf$row$track,
      filename = pf$row$filenames,
      beep_num = 1L,
      beep_start_s = round(as.numeric(time_s), 3),
      clicked_freq_kHz = round(as.numeric(freq_khz), 3),
      stringsAsFactors = FALSE
    ))
    
    updated <- bind_rows(rv$logs, new_entry) %>%
      arrange(row_id, beep_start_s) %>%
      group_by(filename) %>%
      mutate(beep_num = row_number()) %>%
      ungroup()
    
    rv$logs <- updated
    save_logs(updated)
    showNotification(paste0("Logged beep at ", round(time_s, 3), "s"), type = "message", duration = 2)
  }
  
  observeEvent(input$spec_click, {
    req(!is.null(input$spec_click$x))
    pf <- preloaded_file()
    add_beep_entry(pf, input$spec_click$x, input$spec_click$y)
  })
  
  observeEvent(input$accept_cand, {
    pf <- preloaded_file()
    req(length(rv$candidates) > 0, rv$cand_idx > 0L)
    add_beep_entry(pf, rv$candidates[rv$cand_idx], freq_khz = 1.0)
  })
  
  observeEvent(input$undo_click, {
    pf <- preloaded_file()
    file_rows <- which(rv$logs$filename == as.character(pf$row$filenames))
    if (length(file_rows) > 0) {
      updated <- rv$logs[-tail(file_rows, 1), ]
      rv$logs <- updated
      save_logs(updated)
    }
  })
  
  observeEvent(input$clear_file, {
    pf <- preloaded_file()
    updated <- rv$logs %>% filter(filename != as.character(pf$row$filenames))
    rv$logs <- updated
    save_logs(updated)
  })
  
  output$current_beeps_tbl <- renderTable({
    pf <- preloaded_file()
    rv$logs %>%
      filter(filename == as.character(pf$row$filenames)) %>%
      select(beep_num, beep_start_s, clicked_freq_kHz)
  }, digits = 3)
  
  output$summary_logged_tbl <- renderTable({
    if (nrow(rv$logs) == 0) return(data.frame(Message = "No beeps logged yet."))
    rv$logs %>%
      group_by(filename, track) %>%
      summarise(
        beeps_logged = n(),
        first_beep_s = min(beep_start_s),
        .groups = "drop"
      ) %>%
      tail(8)
  }, digits = 3)
  
  output$download_all <- downloadHandler(
    filename = function() "manual_beep_timestamps.csv",
    content = function(file) write.csv(rv$logs, file, row.names = FALSE)
  )
}

shinyApp(ui = ui, server = server)
