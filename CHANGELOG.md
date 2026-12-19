# Changelog

All notable changes to this project will be documented in this file.

## [4.0.0](https://github.com/CoreySpohn/hwoutils/compare/v3.0.0...v4.0.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **hwoutils:** removed conversions.au_to_m, m_to_au, Rearth_to_m, Mearth_to_kg, au_per_yr_to_m_per_s, mjy_per_sr_to_jy_per_arcsec2, jy_per_arcsec2_to_mjy_per_sr, flux_jy_to_mag, geometric_to_spherical_albedo, jd_to_mjd, days_in_year, decimal_year_to_jd, jd_to_decimal_year and epoch.seconds_to_days. Multiply by the matching constant at the call site; docs/migration.md lists each replacement.
* **hwoutils:** hwoutils.provenance.display_key is removed; it had no caller.
* **hwoutils:** hwoutils.provenance.require_stamps is now check_stamps and require_stamp_words is now check_stamp_words; same arguments and returns, no aliases.
* **hwoutils:** get_pad_info returns the pad size per side, not a four-tuple.
* **hwoutils:** Epoch stores a canonical split (jd1 integer-valued, jd2 in [-0.5, 0.5)), so the stored jd1 and jd2 no longer echo the constructor arguments, and == and hash compare instants on one scale. Non-finite parts raise ValueError.

### Features

* **hwoutils:** ABSENT stamp for a fact a product does not have ([38d097e](https://github.com/CoreySpohn/hwoutils/commit/38d097ef5a762603083b48dab40aa273c3e4331c))
* **hwoutils:** add elapsed_seconds, the binary64 clock kernel for static-origin days ([f96355b](https://github.com/CoreySpohn/hwoutils/commit/f96355b91a3c6c11a4bddee5544f234ba6ac9511))
* **hwoutils:** add host_build for one-time float64 builds ([24c524a](https://github.com/CoreySpohn/hwoutils/commit/24c524a992d1a33192a2f39abad989d865519f44))
* **hwoutils:** add HostTable, an N-D host declaration hashed by digest, with HostGrid as its 1D case ([d57c63c](https://github.com/CoreySpohn/hwoutils/commit/d57c63c2a309ac125dda72c42a484b7844e66b21))
* **hwoutils:** add provenance build stamps and owner-relative reads ([4a3ff1e](https://github.com/CoreySpohn/hwoutils/commit/4a3ff1e04a58f9472710d1aa62e943547ee194e9))
* **hwoutils:** add stamp_tree, a digest of a pytree's leaves ([20442f2](https://github.com/CoreySpohn/hwoutils/commit/20442f2898011604e4c578e9e82ee57f75d946de))
* **hwoutils:** add Tie, a block that writes one free value to several leaves ([7d3f219](https://github.com/CoreySpohn/hwoutils/commit/7d3f2193396928230434887b686cfbf8c2619196))
* **hwoutils:** check_stamps and check_stamp_words replace the require names ([fc30cbe](https://github.com/CoreySpohn/hwoutils/commit/fc30cbed0471482eef86efb4b8297324b596d7bc))
* **hwoutils:** digest words for stamps that vary along a batch axis ([b23cb0d](https://github.com/CoreySpohn/hwoutils/commit/b23cb0db3664d32b2cadf44c3f0b9b567424cef3))
* **hwoutils:** fold the FFT shifts into one axis primitive ([0dbb944](https://github.com/CoreySpohn/hwoutils/commit/0dbb944d0a37c7ad9b8df82823728e276e03dbad))
* **hwoutils:** gate on unique program fingerprints, drop the probe, take execution seconds from CI medians ([d8b713a](https://github.com/CoreySpohn/hwoutils/commit/d8b713a810793b6bd37dd6f18666ec43d7f63458))
* **hwoutils:** gate the quick tier on program counts and compile-excluded execution time ([c7ef194](https://github.com/CoreySpohn/hwoutils/commit/c7ef194447481504ed666adf289ccffc9f6d880c))
* **hwoutils:** let an optional bulk field keep None ([c981cb5](https://github.com/CoreySpohn/hwoutils/commit/c981cb5513cd02627c6e28dd028d53ba3994bcc2))
* **hwoutils:** let warn_unverified skip a library's own frames ([e4c8ad1](https://github.com/CoreySpohn/hwoutils/commit/e4c8ad19ffd739e751b71d4048dfa0ffc4c1af36))
* **hwoutils:** name keys in model paths and path functions for owner-relative writes ([59c2ed9](https://github.com/CoreySpohn/hwoutils/commit/59c2ed95700f0153b5a778a5a0b2963ecdd2b436))
* **hwoutils:** optional Gaussian colouring map on AbstractBlock ([584d604](https://github.com/CoreySpohn/hwoutils/commit/584d6044bd156c0fff811839dbec7059c62482a2))
* **hwoutils:** print stored-reference margins in the pytest summary ([3bb4a2d](https://github.com/CoreySpohn/hwoutils/commit/3bb4a2de4e8032f997ca974f4f98c008b49522c3))
* **hwoutils:** public holds_tracer, is_concrete and require_range helpers ([817343a](https://github.com/CoreySpohn/hwoutils/commit/817343a370c08fa5439bc404933f294206bd31db))
* **hwoutils:** read a host knot grid in interp_linear ([6fe73b4](https://github.com/CoreySpohn/hwoutils/commit/6fe73b4555d72f484519ab36fda07a9d23801a4d))
* **hwoutils:** remove display_key ([3de0a5e](https://github.com/CoreySpohn/hwoutils/commit/3de0a5ed4bb43fe708bbbefbecfd983488e51a3d))
* **hwoutils:** remove unused public conversion helpers ([61d218c](https://github.com/CoreySpohn/hwoutils/commit/61d218c920c777a582759a2134b00a7f61e5994e))
* **hwoutils:** store a canonical Epoch split so equality compares instants ([6e6da24](https://github.com/CoreySpohn/hwoutils/commit/6e6da242e289f06023aa749e002d2cd0d36c1789))
* **hwoutils:** stored_reference compares strings and non-finite values, writes compressed, rejects bad bounds and regen values ([a3f8ec7](https://github.com/CoreySpohn/hwoutils/commit/a3f8ec7572ac13c9674e389b63cff9fa11df595b))
* **hwoutils:** stored_reference helper for per-lane npz reference outputs ([ff3d0e9](https://github.com/CoreySpohn/hwoutils/commit/ff3d0e95888f39c407ab056c73f6397a4aba8314))
* **hwoutils:** UnverifiedWarning and warn_unverified ([f76e028](https://github.com/CoreySpohn/hwoutils/commit/f76e028a022012bacc15e12150c8861d4c253fbe))
* **testbudget:** enforce compiled program costs per backend ([c3d184c](https://github.com/CoreySpohn/hwoutils/commit/c3d184ca482d8c881d77bc2161367ec7f84946c6))
* **testbudget:** timing_mode keeps time budgets apart from the deterministic gates ([7571bea](https://github.com/CoreySpohn/hwoutils/commit/7571bead063dc6c43cddea966d8dab4a36bbacee))
* **transforms:** add correlate_separable ([433eb12](https://github.com/CoreySpohn/hwoutils/commit/433eb120e34f2593513bb3b82cf0ba95ebe85d35))


### Bug Fixes

* **hwoutils:** ABSENT is its own sentinel and the warning names the remedy ([3fd4085](https://github.com/CoreySpohn/hwoutils/commit/3fd4085a4ef97a6044534346228e109ee7c1c9e5))
* **hwoutils:** accept any NumPy dtype in host_knot_coordinates ([dc92a30](https://github.com/CoreySpohn/hwoutils/commit/dc92a305b5d28a39bcbc9c3685d4d756c9749113))
* **hwoutils:** accept list or tuple knots and samples in interp_linear ([84a8555](https://github.com/CoreySpohn/hwoutils/commit/84a8555f3237e1e3735853a49f724bc15d752ff0))
* **hwoutils:** bind_reads accepts bracket-leading reads from qualify ([d6fa992](https://github.com/CoreySpohn/hwoutils/commit/d6fa9923e1c4eb2b8b428e65f3a0c1a16cb718b7))
* **hwoutils:** check a concrete pytree leaf by leaf in require_range ([eeb60a9](https://github.com/CoreySpohn/hwoutils/commit/eeb60a9988ffacd65eef3777ac799bc1f580e03c))
* **hwoutils:** coerce record_property values so xdist workers cannot crash ([a663079](https://github.com/CoreySpohn/hwoutils/commit/a663079f490e8ed76bf1a60ffdca6c8bccc21afb))
* **hwoutils:** count complex reference leaves at their real precision and refuse complex times at zero origin ([3c1baba](https://github.com/CoreySpohn/hwoutils/commit/3c1baba5cb3abec29fa795b6441d1fef4ff166ab))
* **hwoutils:** digest static data in stamp_tree ([7c70b5c](https://github.com/CoreySpohn/hwoutils/commit/7c70b5cb576069a25af49a989be6d50577ab466d))
* **hwoutils:** hash the node type in stamp_tree and length-prefix tuple stamp items ([014cb81](https://github.com/CoreySpohn/hwoutils/commit/014cb81ca2a5a6f44c5f8917ef2c7d389ed5d2c3))
* **hwoutils:** host_build casts only on request and refuses a NumPy-only ref ([04b487d](https://github.com/CoreySpohn/hwoutils/commit/04b487d0845721bab4726d6d596a34b392f8c140))
* **hwoutils:** HostTable compares only with tables and refuses lossy narrowing ([1437ad3](https://github.com/CoreySpohn/hwoutils/commit/1437ad3f6ae09c222a23ec6eb2ed3b1fa7032ae9))
* **hwoutils:** HostTable keeps NumPy ufuncs on its values and overrides only equality ([64ecbb3](https://github.com/CoreySpohn/hwoutils/commit/64ecbb3bbadaa960961d611e2816dcf13e9923c3))
* **hwoutils:** leaves contract refuses violations and fails swallowed constructions ([e821d92](https://github.com/CoreySpohn/hwoutils/commit/e821d9278d17c7d1a96c22a5ee289be3d83b6383))
* **hwoutils:** never walk an array as a pytree when HostTable checks for tracers ([98e8a1e](https://github.com/CoreySpohn/hwoutils/commit/98e8a1e2c3b18e6022065b02a3f5ef7d447eea40))
* **hwoutils:** NumPy operands defer to HostTable, so a reflected comparison never runs element-wise ([26f057d](https://github.com/CoreySpohn/hwoutils/commit/26f057d48e86d5647c8e1c1d061df03972ec8a3b))
* **hwoutils:** precision guard flags setter references, wide dtype strings and unused waivers ([c0d6401](https://github.com/CoreySpohn/hwoutils/commit/c0d6401cfe749944271fb9dcfdf7bd57fd5f7f9f))
* **hwoutils:** precision guard requires PREC ids in waivers and refuses bare enable_x64 ([2d77920](https://github.com/CoreySpohn/hwoutils/commit/2d7792008f8df4ffc028cdf0ce844dd53aeb4bcc))
* **hwoutils:** read tracer guards and the precision_pair bound check through the leaf helpers ([344363b](https://github.com/CoreySpohn/hwoutils/commit/344363bb18d44b83597fbca02b0b5d2b606fee5a))
* **hwoutils:** refuse non-integer digest words ([26576ad](https://github.com/CoreySpohn/hwoutils/commit/26576ad1ac4a3a75e90ecaa6df0e4e4955c6399e))
* **hwoutils:** refuse object and typed-key leaves in stamp_tree ([28f7cf5](https://github.com/CoreySpohn/hwoutils/commit/28f7cf50a2a3cf9c24a1e87998157880df477851))
* **hwoutils:** require_range names the argument for a non-number and checks concrete leaves of a mixed container ([963248b](https://github.com/CoreySpohn/hwoutils/commit/963248b19da780a67a9f6f6975ebdf615e6e8bcb))
* **hwoutils:** require_range prints an infinite bound with an open bracket ([cc5c60a](https://github.com/CoreySpohn/hwoutils/commit/cc5c60a2db1b61dd89209aaec5bc6c872b1d9766))
* **hwoutils:** take elapsed_seconds precision from real floating reference leaves only ([e8c7773](https://github.com/CoreySpohn/hwoutils/commit/e8c777339066aa519ddb7f72114d2952ab4c6752))
* **testbudget:** compile_budget counts programs loaded from the persistent cache ([d33471e](https://github.com/CoreySpohn/hwoutils/commit/d33471ef80e337c21fdd748db780843911d2955f))
* **transforms:** refuse a non-floating image in correlate_separable ([6bc5149](https://github.com/CoreySpohn/hwoutils/commit/6bc514903eb38cb517b6ba58e19ce8826985fe02))

## [3.0.0](https://github.com/CoreySpohn/hwoutils/compare/v2.1.0...v3.0.0) (2026-11-27)


### ⚠ BREAKING CHANGES

* **leaves:** strong JAX floats keep their precision; canonical(precision=); tree checks against the tree's own precision
* **fft:** remove the unused phasor argument and reduce shifts by the padded length
* **fft:** keep complex input complex, crop each axis by its own length, refuse clamped complex
* **epoch:** name the date dialect with jd= or mjd= and refuse a bare number

### Features

* add GM_SUN_AU3_PER_D2 to constants ([86559b6](https://github.com/CoreySpohn/hwoutils/commit/86559b6da329528390cc77c29a2ded5727ec3bd2))
* **blocks:** blocks declare walls and model nodes declare tied fields checked by check_ties ([387845c](https://github.com/CoreySpohn/hwoutils/commit/387845cdeb5255deb0801ce7a902091d475dbd67))
* **epoch:** name the date dialect with jd= or mjd= and refuse a bare number ([c695147](https://github.com/CoreySpohn/hwoutils/commit/c695147a7aff8b2d7bf24e1ee1108aa1b2e95c34))
* **hwoutils:** add interp_linear, a typed table reader linear in its values ([e8f7d22](https://github.com/CoreySpohn/hwoutils/commit/e8f7d2200a80e5293755c356096adb4aae0b3b19))
* **leaves:** add leaf converters, predicates, HostGrid, entry check and a report-only contract plugin ([4b32d22](https://github.com/CoreySpohn/hwoutils/commit/4b32d225084e6d025be27f30d577f311fa2b569b))
* **leaves:** let a HostGrid convert through np.asarray ([456fea3](https://github.com/CoreySpohn/hwoutils/commit/456fea3ceca1e34c02a0922f963a5dcbf872d723))
* **leaves:** strong JAX floats keep their precision; canonical(precision=); tree checks against the tree's own precision ([19c1d81](https://github.com/CoreySpohn/hwoutils/commit/19c1d8164ab118addca1df8a5cb55e64663e139e))
* **memory:** estimate, batch or refuse before a large allocation ([25af478](https://github.com/CoreySpohn/hwoutils/commit/25af478c4b6392089da3aea5ad011307ce18579b))
* **precision:** add hwoutils.precision and hwoutils.numerics with PrecisionError ([f8c3f48](https://github.com/CoreySpohn/hwoutils/commit/f8c3f48d7b4aead548c94e94e6ccba6ecb58a41a))
* **testing:** precision lanes, closure and pair helpers, report-only precision guard ([f43acfe](https://github.com/CoreySpohn/hwoutils/commit/f43acfefe0161477d3e0bba61f00785c88ae3012))


### Bug Fixes

* **blocks:** check_ties covers a written source only through an entry that writes the derived field and reads or writes that source ([600c82a](https://github.com/CoreySpohn/hwoutils/commit/600c82ab714ed463af1c5ade77aa2db23f56efd3))
* **conversions:** combine Jy and h constants first so float32 does not underflow ([17fc72e](https://github.com/CoreySpohn/hwoutils/commit/17fc72e5d5d603294255afabcdd39e06a857fd21))
* **fft:** build the shift phase ramp from the shift so complex64 takes the right Nyquist branch ([cfbd7a2](https://github.com/CoreySpohn/hwoutils/commit/cfbd7a24bb9211294646a4a4ba95fedc72795819))
* **fft:** keep complex input complex, crop each axis by its own length, refuse clamped complex ([8a98ccc](https://github.com/CoreySpohn/hwoutils/commit/8a98cccaefcaa1cfb4083657a9bb81a8d348c815))
* **fft:** remove the unused phasor argument and reduce shifts by the padded length ([2291879](https://github.com/CoreySpohn/hwoutils/commit/229187939341cbed61cbf9a8fe2c22bf455b4655))
* **leaves:** accept typed keys, skip equinox modules, refuse overflow, flag bfloat16, and document the leaf rule ([f949801](https://github.com/CoreySpohn/hwoutils/commit/f949801b2ca254944fd45fb74a03e9ae2108fc27))
* **leaves:** exempt equinox wrappers but not eqx.Partial, and truncate values in refusal messages ([f8f9aaa](https://github.com/CoreySpohn/hwoutils/commit/f8f9aaabce76694847673c3308af48c7ac4568f1))
* **leaves:** refuse non-fitting integers and float overflow or underflow, reject typed keys, exempt only equinox.nn ([6c44957](https://github.com/CoreySpohn/hwoutils/commit/6c44957489415b9941561ac17401b632165663cc))
* **leaves:** show a HostGrid's ends as plain floats ([7cdac9c](https://github.com/CoreySpohn/hwoutils/commit/7cdac9c2ba783562bb7a5ffeb44672c381f97473))
* **leaves:** stage canonical conversions on a device of the target sharding, not on the CPU backend ([955b974](https://github.com/CoreySpohn/hwoutils/commit/955b974955a124986ec9a0ea0127f22887711591))
* **leaves:** stage canonical conversions on the target device so no leaf is built on the default device ([1741eb1](https://github.com/CoreySpohn/hwoutils/commit/1741eb1447219e3841ae846e1ac75db1afdc4d6d))
* **leaves:** take the source dtype from traced leaves ([967bffb](https://github.com/CoreySpohn/hwoutils/commit/967bffb1cafb63b83726b6cec2b01ca6b85b9d22))
* **precision:** host values never set a precision; canonical keeps bulk storage; one wavelength tolerance ([3dafdf9](https://github.com/CoreySpohn/hwoutils/commit/3dafdf989502313d40382b0756ad4c89e61f3da2))
* **testing:** set the lane before conftests import, scale-aware precision_pair, zero is not a tolerance ([612f331](https://github.com/CoreySpohn/hwoutils/commit/612f3318e7db877bea9e2e87d7c33d28179f9562))

## [2.1.0](https://github.com/CoreySpohn/hwoutils/compare/v2.0.0...v2.1.0) (2026-11-20)


### Miscellaneous Chores

* release 2.1.0 ([314218c](https://github.com/CoreySpohn/hwoutils/commit/314218c18b4358752365f1eb7b9342adcdc618a6))

## [2.0.0](https://github.com/CoreySpohn/hwoutils/compare/v1.15.0...v2.0.0) (2026-11-19)


### ⚠ BREAKING CHANGES

* add Measure and conservative footprint integration and remove the raw-array rebinning APIs
* one spectral vocabulary with SpectralBreaks, band-keyed Quadrature and edges-only bands
* give PixelGrid corners, extent, radius and to_lod, and bin radial profiles on the image grid

### Features

* add Measure and conservative footprint integration and remove the raw-array rebinning APIs ([4594693](https://github.com/CoreySpohn/hwoutils/commit/4594693fd3c6e348bc779c1a0a1b44fc6ee8c7d1))
* frame coordinate model, point-density images, tabulated transmission, trapezoid weights, photometric helpers and stationary Gaussian fields ([5b3ae4e](https://github.com/CoreySpohn/hwoutils/commit/5b3ae4e8d123dd22796e1766bde3164a84fd192c))
* give PixelGrid corners, extent, radius and to_lod, and bin radial profiles on the image grid ([5066221](https://github.com/CoreySpohn/hwoutils/commit/506622120f26751b0650f595f01314c032a437a2))
* images declare their reconstruction and resample gains an exact band-limited mode ([0d980a3](https://github.com/CoreySpohn/hwoutils/commit/0d980a31d9c226379f7c0b3e52241562fd9f3864))
* images declare what lies outside the array, with an even extension for resampling ([7aa0dfb](https://github.com/CoreySpohn/hwoutils/commit/7aa0dfb2ba98ca37939e97fd3b5165bd0694da11))
* JAX-free constants, MJD conversions, Planck photon radiance and grid and band owner helpers ([6844a9f](https://github.com/CoreySpohn/hwoutils/commit/6844a9fb1cbbaf3369545aefade0d07c265d0a6d))
* one spectral vocabulary with SpectralBreaks, band-keyed Quadrature and edges-only bands ([27e58ac](https://github.com/CoreySpohn/hwoutils/commit/27e58ac062f5245e922b99bf02f4070d3ca37f28))
* publish the internal-references guard as a dependency-free pre-commit script hook ([7ea5d77](https://github.com/CoreySpohn/hwoutils/commit/7ea5d7702932e170cccf0071bfa865754c5ebff1))
* shared band, quadrature and pixel-grid types with a grid-aware resample ([80b5fca](https://github.com/CoreySpohn/hwoutils/commit/80b5fca8654c35185407bb2e7b070928ddfb1461))
* shared internal-references guard module, CLI and pytest plugin ([724d965](https://github.com/CoreySpohn/hwoutils/commit/724d965fee79c0aaac26078d8265859609f0a2e5))
* **spectral:** add rebin_bands on an overlap kernel shared with rebin_flux ([e178067](https://github.com/CoreySpohn/hwoutils/commit/e1780677ab8bcdebcfef12574f844d20c31d5a16))
* **spectral:** collect declared spectral breakpoints from nested models for knot-split quadrature ([e9348ce](https://github.com/CoreySpohn/hwoutils/commit/e9348cef55e70a4f609831bd5faf5b9d0154811d))


### Bug Fixes

* **deps:** require equinox 0.13.2, the first release that imports with jaxlib 0.8 ([c614f7a](https://github.com/CoreySpohn/hwoutils/commit/c614f7a8e4b210e0f6c981b6babf40633c00f2b7))
* **grids:** restrict band-limited resampling to the source footprint ([fd3916b](https://github.com/CoreySpohn/hwoutils/commit/fd3916b6da23357a1aad1411e96b1a62e12f8254))
* keep edge pixel centres finite when map_coordinates fills with NaN ([d57c163](https://github.com/CoreySpohn/hwoutils/commit/d57c1631abee81b750a74021565a2d188dd9677a))

## [1.15.0](https://github.com/CoreySpohn/hwoutils/compare/v1.14.0...v1.15.0) (2026-11-16)


### Features

* **hwoutils:** a reference epoch for day offsets, held as a two-part Julian date on one time scale ([77d8db6](https://github.com/CoreySpohn/hwoutils/commit/77d8db649dffbfe7c7e8601a80c31ed54c6fe1c0))


### Bug Fixes

* **hwoutils:** look fixtures up by node id on pytest before 8.1 ([80869c4](https://github.com/CoreySpohn/hwoutils/commit/80869c4c4314a1e69820702c79dec24d9417f8dc))

## [1.14.0](https://github.com/CoreySpohn/hwoutils/compare/v1.13.0...v1.14.0) (2026-11-08)


### Features

* **testbudget:** charge fixture setup to its users, module mode, tier reasons, session JSON ([eec97f2](https://github.com/CoreySpohn/hwoutils/commit/eec97f2be6441b834fe749afd780f928d6cc53ca))


### Bug Fixes

* **testbudget:** charge the fixtures a test resolved, count cache loads in module program budgets ([85f0d91](https://github.com/CoreySpohn/hwoutils/commit/85f0d91a6bba1e721c3b56c9ef63cb2a49ee9da8))
* **testbudget:** link fixtures a setup looks up while cached to the fixture that looked them up ([761c9a1](https://github.com/CoreySpohn/hwoutils/commit/761c9a1a02dd3ca922aabc7776f1eccaf4573db9))
* **testbudget:** share fixtures set up inside other fixtures, snapshot users at call end, count loads when they close ([1dee427](https://github.com/CoreySpohn/hwoutils/commit/1dee4273f59c17f64abc8039d0bc2b28a8f5e9a1))

## [1.13.0](https://github.com/CoreySpohn/hwoutils/compare/v1.12.0...v1.13.0) (2026-11-08)


### Features

* **testbudget:** record compile seconds and add module_compile_seconds budgets ([47a3fb8](https://github.com/CoreySpohn/hwoutils/commit/47a3fb8bf50f5461d27861010f1fb98c60fe73ba))


### Bug Fixes

* **testbudget:** key modules by relative path, judge revisits cumulatively, reset hits globally ([3c1bcfd](https://github.com/CoreySpohn/hwoutils/commit/3c1bcfd88462b2b72256155da6396a68d0da7ead))
* **testbudget:** reset pending cache hits per thread and cover module key precedence ([efdcddc](https://github.com/CoreySpohn/hwoutils/commit/efdcddcf1028862f50bf37456ba1bab069ad8c88))
* **testbudget:** sum module budgets across xdist workers and pair nested cache hits ([ddecd84](https://github.com/CoreySpohn/hwoutils/commit/ddecd84462601de14228ff58e7c871d624a155dd))

## [1.12.0](https://github.com/CoreySpohn/hwoutils/compare/v1.11.0...v1.12.0) (2026-11-07)


### Features

* **conversions:** MJy/sr and Jy/arcsec^2 surface-brightness conversions ([f291d82](https://github.com/CoreySpohn/hwoutils/commit/f291d827c3ff7384e02b0ce3a1e8c6c470f30b0f))

## [1.11.0](https://github.com/CoreySpohn/hwoutils/compare/v1.10.0...v1.11.0) (2026-11-05)


### Features

* **constants:** add IAU 2015 nominal solar radius Rsun2m and Rsun2AU ([602295d](https://github.com/CoreySpohn/hwoutils/commit/602295d5f064eca5b74cff70f244d0c848cf0853))
* **testbudget:** pytest guard for per-test time, memory ceiling, compile counts and trend file ([7303554](https://github.com/CoreySpohn/hwoutils/commit/73035540db0e4ed7c6066b9c2cb17c1ae3799b7e))


### Bug Fixes

* **hwoutils:** preserve rotation center tuple type ([683aa52](https://github.com/CoreySpohn/hwoutils/commit/683aa5221a04775956076cc4b96b59a38a5e2bc7))

## [1.10.0](https://github.com/CoreySpohn/hwoutils/compare/v1.9.0...v1.10.0) (2026-09-14)


### Features

* **transforms:** add conservative rebin_flux and correct rotation/interpolation edge cases ([c106f3e](https://github.com/CoreySpohn/hwoutils/commit/c106f3e24bf39f22af1aea0f43503f4a0dc8a260))

## [1.9.0](https://github.com/CoreySpohn/hwoutils/compare/v1.8.0...v1.9.0) (2026-07-10)


### Features

* **conversions:** AB mag &lt;-&gt; Jy helpers (astropy-exact zero point; canonical home for orbix/skyscapes/jaxedith) ([b11640e](https://github.com/CoreySpohn/hwoutils/commit/b11640ebef5078317d058421018a7173980a3253))

## [1.8.0](https://github.com/CoreySpohn/hwoutils/compare/v1.7.0...v1.8.0) (2026-06-23)


### Miscellaneous Chores

* release 1.8.0 ([f831550](https://github.com/CoreySpohn/hwoutils/commit/f831550e6e786e655e405b51050e5c538f08f940))

## [1.7.0](https://github.com/CoreySpohn/hwoutils/compare/v1.6.1...v1.7.0) (2026-06-23)


### Features

* Add rotate_image fft function ([0a9c48e](https://github.com/CoreySpohn/hwoutils/commit/0a9c48e572084fed8998244e50c692d9778d9c7f))
* Add Zenodo info ([542caa0](https://github.com/CoreySpohn/hwoutils/commit/542caa058e273532459db5d074d179e666c75700))

## [1.6.1](https://github.com/CoreySpohn/hwoutils/compare/v1.6.0...v1.6.1) (2026-05-25)


### Bug Fixes

* Update naming to match conventions ([75ee546](https://github.com/CoreySpohn/hwoutils/commit/75ee5468287d0dccb3ae95985e541aa68f6a35a6))

## [1.6.0](https://github.com/CoreySpohn/hwoutils/compare/v1.5.1...v1.6.0) (2026-05-22)


### Features

* Albedo conversion ([4828f28](https://github.com/CoreySpohn/hwoutils/commit/4828f28febae437ffbcd0336918a8dc5ef22322d))
* New basic conversions ([115dc49](https://github.com/CoreySpohn/hwoutils/commit/115dc4917eb446471ea687a6d59cbba4ca144f53))

## [1.5.1](https://github.com/CoreySpohn/hwoutils/compare/v1.5.0...v1.5.1) (2026-04-23)


### Bug Fixes

* **interp:** use Keys cubic convolution for order=3 ([b673b02](https://github.com/CoreySpohn/hwoutils/commit/b673b02d575582a5c47214a1254d5b19a301b83c))

## [1.5.0](https://github.com/CoreySpohn/hwoutils/compare/v1.4.0...v1.5.0) (2026-04-13)


### Features

* Add simple area conversions ([0925c89](https://github.com/CoreySpohn/hwoutils/commit/0925c89c17d4119f451d2e63aa27224826411a48))
* add snapshot module for reproducible workspace tracking ([03699dd](https://github.com/CoreySpohn/hwoutils/commit/03699dd11257e47cd55876cac6cee05d3fee6cd2))

## [1.4.0](https://github.com/CoreySpohn/hwoutils/compare/v1.3.1...v1.4.0) (2026-03-04)


### Features

* Add fft utility functions ([0aa89ac](https://github.com/CoreySpohn/hwoutils/commit/0aa89acdcc67026b182290d999988d3134ec5ab9))


### Bug Fixes

* Remove hardcoded dtype in fft shift functions ([4d90db2](https://github.com/CoreySpohn/hwoutils/commit/4d90db2d6fcb0546857d20fd51694572e0057f15))

## [1.3.1](https://github.com/CoreySpohn/hwoutils/compare/v1.3.0...v1.3.1) (2026-02-26)


### Bug Fixes

* Set minimum jax version ([6e5193d](https://github.com/CoreySpohn/hwoutils/commit/6e5193d858591aa5e5f5a1d85146f1fbd4882044))

## [1.3.0](https://github.com/CoreySpohn/hwoutils/compare/v1.2.0...v1.3.0) (2026-02-26)


### Features

* Add gaussian FWHM constant ([f3690c0](https://github.com/CoreySpohn/hwoutils/commit/f3690c0f2a7bde4fb550a8d1c2b526c66bb6369c))

## [1.2.0](https://github.com/CoreySpohn/hwoutils/compare/v1.1.0...v1.2.0) (2026-02-25)


### Features

* Adding jax configuration utility functions ([a20e203](https://github.com/CoreySpohn/hwoutils/commit/a20e203abc8fd3f1fc9c26e586023da9c215acf9))

## [1.1.0](https://github.com/CoreySpohn/hwoutils/compare/v1.0.0...v1.1.0) (2026-02-23)


### Features

* Adding basic tests ([9010750](https://github.com/CoreySpohn/hwoutils/commit/901075009e812c16c90eacd6e257ef308164d9d4))


### Bug Fixes

* Fix the calculation in map_coordinates to compute the full product for interpolation ([b453aeb](https://github.com/CoreySpohn/hwoutils/commit/b453aeb4905199802dcb931bb36b1b88a9d0d456))

## 1.0.0 (2026-02-21)


### Features

* Initial migration of repeated code ([9150db9](https://github.com/CoreySpohn/hwoutils/commit/9150db9bac1368570d4177504377862668e5c164))

## [Unreleased]

### Added

- `constants` module with consolidated physical constants from orbix and coronagraphoto
- `conversions` module with JAX-native unit conversion functions
- `map_coordinates` module with cubic spline interpolation (from JAX PR #14218)
- `transforms` module with `resample_flux`, `ccw_rotation_matrix`, and `shift_image`
