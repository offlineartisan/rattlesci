rattle_crate = meson.current_source_dir() / 'rattle_signal'
cargo = find_program('cargo', native: true, required: get_option('rattle'))

if cargo.found()
  rattle_proved = get_option('rattle-proved')
  # Cargo's own name for the library, and how an extension finds a library next to it.
  if host_machine.system() == 'darwin'
    rattle_outputs = ['libscipy_rattle.dylib']
    rattle_origin = '@loader_path'
  else
    rattle_outputs = ['libscipy_rattle.so']
    rattle_origin = '$ORIGIN'
  endif
  if rattle_proved
    # Linked by libscipy_rattle.so and found through its $ORIGIN rpath.
    rattle_outputs += ['librattle_signal_rattle.so']
  endif

  rattle_linker = ''
  foreach part: cc.cmd_array()
    if rattle_linker == '' and not part.startswith('-') and fs.name(part) not in ['ccache', 'sccache', 'distcc', 'icecc', 'env']
      rattle_linker = part
    endif
  endforeach
  if rattle_linker == ''
    rattle_linker = cc.cmd_array()[-1]
  endif

  rattle_lib = custom_target('scipy_rattle',
    output: rattle_outputs,
    depfile: 'scipy_rattle.d',
    command: [py3, files('../../tools/rattle/cargo_build.py'),
      '--cargo', cargo, '--crate', rattle_crate,
      '--out-dir', '@OUTDIR@', '--depfile', '@DEPFILE@',
      rattle_proved ? ['--proved'] : [],
      '--linker', rattle_linker],
    console: true,
    install: true,
    install_dir: py3.get_install_dir() / 'scipy' / '_rattle',
    install_tag: 'runtime',  # Meson guesses this for .so but not for .dylib
  )

  _rattle_pxd = [
    fs.copyfile('__init__.py'),
    fs.copyfile('_abi.pxd'),
  ]
  rattle_cython_gen = generator(cython,
    arguments: cython_args,
    output: '@BASENAME@.c',
    depends: [_cython_tree, _rattle_pxd])

  foreach area: ['design', 'fft', 'interp1d', 'interpnd', 'ndfilters', 'ndgeom',
                 'sigconv', 'sigfilt']
    py3.extension_module('_c_' + area,
      rattle_cython_gen.process('_c_' + area + '.pyx'),
      c_args: cython_c_args,
      dependencies: np_dep,
      link_with: rattle_lib[0],
      link_args: version_link_args,
      install_rpath: rattle_origin,
      install: true,
      subdir: 'scipy/_rattle'
    )
  endforeach
endif

py3.install_sources(['__init__.py'], subdir: 'scipy/_rattle')
subdir('tests')
