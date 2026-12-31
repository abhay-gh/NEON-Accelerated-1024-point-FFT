# Vitis 2022.1 reproducible build script
# Run from repo root:
#   source /path/to/Vitis/2022.1/settings64.sh
#   xsct scripts/build.tcl

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/.."]

set ws_dir     "$repo_root/vitis_ws"
set xsa_file   "$repo_root/hw/fft1024.xsa"
set plat_name  "fft1024_platform"

# Configurable options
#   Optimization: "Optimize most (-O3)" or "None (-O0)"
set opt_level  "Optimize most (-O3)"
#   STDIO port:   "ps7_coresight_comp_0" (JTAG DCC) or "ps7_uart_1" (USB-UART)
set stdio_port "ps7_coresight_comp_0"

if {![file exists $xsa_file]} {
    puts "ERROR: Hardware XSA not found at $xsa_file"
    exit 1
}

# Helper: patch _HEAP_SIZE in generated lscript.ld without brittle regex backrefs
proc set_heap_size {lscript_path heap_hex} {
    if {![file exists $lscript_path]} {
        puts "WARNING: $lscript_path not found; skipping heap resize."
        return
    }
    set fp [open $lscript_path r]
    set lines [split [read $fp] "\n"]
    close $fp

    set out {}
    set found 0
    foreach line $lines {
        if {[string match "*_HEAP_SIZE =*" $line] && [regexp {0x[0-9a-fA-F]+;} $line]} {
            regsub {0x[0-9a-fA-F]+;} $line "${heap_hex};" line
            set found 1
        }
        lappend out $line
    }
    if {!$found} {
        puts "WARNING: _HEAP_SIZE line not found in $lscript_path"
    }
    set fp [open $lscript_path w]
    puts -nonewline $fp [join $out "\n"]
    close $fp
}

# Helper: apply common NE10 + FFTW3 + NEON compiler/linker flags
proc configure_fft_app {app_name repo_root ws_dir opt_level} {
    app config -name $app_name -set compiler-optimization $opt_level

    # Ensure NEON is enabled (GCC evaluates -mfpu left-to-right; last wins)
    app config -name $app_name -add compiler-misc "-mfpu=neon"
    app config -name $app_name -add linker-misc   "-mfpu=neon"

    # Include & library search paths
    app config -name $app_name -add include-path        "$repo_root/libs/ne10/include"
    app config -name $app_name -add include-path        "$repo_root/libs/fftw/include"
    app config -name $app_name -add library-search-path "$repo_root/libs/ne10/lib"
    app config -name $app_name -add library-search-path "$repo_root/libs/fftw/lib"

    # Exact left-to-right link order (m must come last)
    app config -name $app_name -add libraries fftw3f
    app config -name $app_name -add libraries NE10
    app config -name $app_name -add libraries m

    # Raise heap to 256 KB for FFTW3 dynamic planner allocation
    set_heap_size "$ws_dir/$app_name/src/lscript.ld" "0x40000"
}

puts ">>> Creating workspace at $ws_dir"
file mkdir $ws_dir
setws $ws_dir

# 1. Platform + Standalone (Bare-Metal) domain
puts ">>> Creating platform '$plat_name' from $xsa_file"
platform create -name $plat_name \
    -hw $xsa_file \
    -proc ps7_cortexa9_0 \
    -os standalone \
    -out $ws_dir

platform active $plat_name
domain active standalone_domain
bsp config stdin  $stdio_port
bsp config stdout $stdio_port
bsp regenerate

# 2. FreeRTOS domain
puts ">>> Adding FreeRTOS domain"
domain create -name freertos_ps7_cortexa9_0 \
    -os freertos10_xilinx \
    -proc ps7_cortexa9_0
domain active freertos_ps7_cortexa9_0
bsp config stdin  $stdio_port
bsp config stdout $stdio_port
bsp regenerate

puts ">>> Generating platform and BSPs..."
platform generate

# 3. Bare-metal application
set bm_app "fft1024_baremetal"
puts ">>> Creating & building $bm_app"
app create -name $bm_app \
    -platform $plat_name \
    -domain standalone_domain \
    -template {Empty Application(C)}
importsources -name $bm_app -path "$repo_root/src/baremetal"
importsources -name $bm_app -path "$repo_root/src/common"
configure_fft_app $bm_app $repo_root $ws_dir $opt_level
app build -name $bm_app

# 4. FreeRTOS application
set rtos_app "fft1024_freertos"
puts ">>> Creating & building $rtos_app"
app create -name $rtos_app \
    -platform $plat_name \
    -domain freertos_ps7_cortexa9_0 \
    -template {Empty Application(C)}
importsources -name $rtos_app -path "$repo_root/src/freertos"
importsources -name $rtos_app -path "$repo_root/src/common"
configure_fft_app $rtos_app $repo_root $ws_dir $opt_level
app build -name $rtos_app

puts ">>> DONE! Open Vitis with workspace: $ws_dir"
