project('ScratchDetect', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.64.0',
  version : '1.0.0'
)

sources = [
  'src/core/acontrario.cpp',
  'src/core/analysis.cpp',
  'src/core/motion.cpp',
  'src/core/render.cpp',
  'src/core/scenecut.cpp',
  'src/core/spatial.cpp',
  'src/core/temporal.cpp',
  'src/avs_plugin.cpp',
  'src/vs_plugin.cpp',
]

# Vendored AviSynth+ (3.7.5) and VapourSynth (API 4) headers.
incs = include_directories('include/avisynth', 'include/vapoursynth', 'src')

cxx = meson.get_compiler('cpp')
msvc = cxx.get_argument_syntax() == 'msvc'
clang_cl = cxx.get_id() == 'clang-cl'

if msvc
  add_project_arguments('/D_CRT_SECURE_NO_WARNINGS', language : 'cpp')
  if clang_cl
    add_project_arguments('/clang:-ffp-contract=off', language : 'cpp')
  endif
else
  add_project_arguments('-Wall', '-Wextra', '-ffp-contract=off', language : 'cpp')
endif

if host_machine.system() == 'windows'
  windows = import('windows')
  sources += windows.compile_resources('src/scratchdetect.rc', include_directories : incs)
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'), 'vapoursynth')
endif

shared_module('ScratchDetect', sources,
  include_directories : incs,
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Motion estimator on known synthetic warps (meson test); not part of wheel builds.
if not get_option('python_package')
  motion_test = executable('motion_test', ['test/motion_test.cpp', 'src/core/motion.cpp'],
    include_directories : incs,
    install : false
  )
  test('motion', motion_test, timeout : 300)
endif

# Single-thread timing with phase breakdown (not run by meson test).
if not get_option('python_package')
  executable('bench', ['test/bench.cpp', 'src/core/acontrario.cpp', 'src/core/motion.cpp', 'src/core/scenecut.cpp',
                       'src/core/spatial.cpp', 'src/core/temporal.cpp'],
    include_directories : incs,
    cpp_args : ['-DSD_PROFILE'],
    install : false
  )
endif

# Edge change ratio of consecutive frames (comparison with the reference; not run by meson test).
if not get_option('python_package')
  executable('ecr_dump', ['test/ecr_dump.cpp', 'src/core/scenecut.cpp'], include_directories : incs, install : false)
endif

# Whole analysis with N threads over frames in memory (not run by meson test).
if not get_option('python_package')
  executable('bench_mt', ['test/bench_mt.cpp', 'src/core/acontrario.cpp', 'src/core/analysis.cpp', 'src/core/motion.cpp',
                          'src/core/scenecut.cpp', 'src/core/spatial.cpp', 'src/core/temporal.cpp'],
    include_directories : incs, cpp_args : ['-DSD_PROFILE'], install : false)
endif
