project('ScratchDetect', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.64.0',
  version : '0.3.0'
)

# Analysis code shared by the plugin, the tests and the benchmarks.
core = [
  'src/core/acontrario.cpp',
  'src/core/analysis.cpp',
  'src/core/consensus.cpp',
  'src/core/cpu.cpp',
  'src/core/motion.cpp',
  'src/core/scenecut.cpp',
  'src/core/spatial.cpp',
  'src/core/temporal.cpp',
]

sources = core + [
  'src/core/render.cpp',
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

# Kernels (src/core/kernels_impl.hpp), one static library per instruction set, chosen at runtime (cpu.cpp). The C
# kernels are compiled without auto-vectorisation: they are the scalar reference of the kernel test.
if cxx.get_id() == 'gcc'
  novec = ['-fno-tree-vectorize']
elif clang_cl
  novec = ['/clang:-fno-vectorize', '/clang:-fno-slp-vectorize']
elif msvc
  novec = []
else
  novec = ['-fno-vectorize', '-fno-slp-vectorize']
endif
tiers = {'c' : novec}
cpu = host_machine.cpu_family()
if cpu == 'x86_64'
  plain = msvc and not clang_cl
  tiers += {
    'sse2' : [],
    'sse41' : plain ? [] : ['-msse4.1'],
    'avx' : plain ? ['/arch:AVX'] : ['-mavx'],
    'avx2' : plain ? ['/arch:AVX2'] : ['-mavx2'],
  }
elif cpu == 'aarch64'
  tiers += {'neon' : []}  # NEON is part of the AArch64 base set
endif
kernel_libs = []
foreach name, args : tiers
  kernel_libs += static_library('kernels_' + name, 'src/core/kernels_' + name + '.cpp',
    include_directories : incs,
    cpp_args : args,
    gnu_symbol_visibility : 'hidden',
    pic : true
  )
endforeach

if host_machine.system() == 'windows'
  windows = import('windows')
  sources += windows.compile_resources('src/scratchdetect.rc', include_directories : incs)
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules. Only the host entry points
# are exported (GCC and Clang would also export weak instances of the standard library).
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib',
                    'link_args' : ['-Wl,-exported_symbol,_VapourSynthPluginInit2', '-Wl,-exported_symbol,_AvisynthPluginInit3']}
elif host_machine.system() != 'windows'
  module_kwargs += {'link_args' : ['-Wl,--version-script=' + meson.current_source_dir() / 'src/exports.map'],
                    'link_depends' : 'src/exports.map'}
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
  link_with : kernel_libs,
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

if not get_option('python_package')
  # Every kernel tier of this CPU against the C kernels on random data, and the motion estimator on known synthetic
  # warps (meson test).
  kernel_test = executable('kernel_test', ['test/kernel_test.cpp', 'src/core/cpu.cpp'],
    include_directories : incs, link_with : kernel_libs, install : false)
  test('kernels', kernel_test, timeout : 300)
  motion_test = executable('motion_test', ['test/motion_test.cpp'] + core,
    include_directories : incs, link_with : kernel_libs, install : false)
  test('motion', motion_test, timeout : 300)

  # Not run by meson test: single-thread timing with phase breakdown, the whole analysis with N threads, the edge
  # change ratio of consecutive frames (comparison with the reference), all results as text (comparing platforms).
  executable('bench', ['test/bench.cpp'] + core,
    include_directories : incs, link_with : kernel_libs, cpp_args : ['-DSD_PROFILE'], install : false)
  executable('bench_mt', ['test/bench_mt.cpp'] + core,
    include_directories : incs, link_with : kernel_libs, cpp_args : ['-DSD_PROFILE'], install : false)
  executable('dump', ['test/dump.cpp'] + core, include_directories : incs, link_with : kernel_libs, install : false)
  executable('motion_dump', ['test/motion_dump.cpp'] + core,
    include_directories : incs, link_with : kernel_libs, install : false)
  executable('ecr_dump', ['test/ecr_dump.cpp'] + core,
    include_directories : incs, link_with : kernel_libs, install : false)
endif
