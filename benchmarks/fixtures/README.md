# Benchmark result fixtures

The result files of Benchmark jobs that the gate's tests read. GitHub deletes a run's artifacts
after 90 days (these from 2027-01-18), so the repository keeps them: `test_verdict_table.py`
runs `compare.py` on them, and `calibration.json` is rebuilt from them.

Each directory is one `bench` job, named by its GitHub Actions job id. It holds the job's
`base.jsonl` and `head.jsonl`, the rows `run.py` writes, compressed with `gzip -n -9` (no name and
no time in the header, so the same file gives the same bytes). The sha256 values are of the
uncompressed files. `test_verdict_table.py` checks this table: each directory has one row, each
row names a directory, the sha256 values are those of its files, and the Sample cell agrees with
`calibration.json`.

- Jobs 121839456956 and 121873437875 are attempts 1 and 2 of `bench (multi)` in run 40398791765,
  on pull request #526: both measured the same two builds, and attempt 1 alone reported a
  regression of `multi/pipeline/cold` CPU, under the gate that compared the two sides' medians.
  `test_verdict_table.py` reads them by their job ids.
- Job 118715583214, the `multi` job of run 39422515292 attempt 3, is also the fixture that rows 5
  to 7 of `test_verdict_table.py` scale: of the `multi` A/A samples in `calibration.json` when it
  was chosen, it is the one whose median per-rep ratio of `multi/pipeline/cold` `cpu_s` is nearest
  to 1 (+0.075%, sample 3). The tests read it by its job id, so a recalibration that drops it from
  `calibration.json` keeps it here, with `—` in its Sample cell.
- Job 147107889680 is the `bench (multi)` job of run 47956556950 attempt 1, on pull request #617.
  It measured base `84372e2` against GitHub's merge `fea87598`, and the gate of `84372e2` reported
  `multi/task/touch` wall and CPU as REGRESSION. The repository keeps it as the record of that
  result, and `test_verdict_table.py` reads it by its job id.
- Job 145706663127, the `multi` job of run 47530592404 attempt 1, is A/A sample 10 of
  `calibration.json` and the control that the localized rows of `test_verdict_table.py` edit. The
  tests read it by its job id, so a recalibration that drops it from `calibration.json` keeps it
  here, with `—` in its Sample cell.
- Every other job is an A/A sample of `calibration.json`. A job's Sample cell is its sample number
  in `calibration.json`, or `—` when `calibration.json` does not hold the job.

| Job | Sample | Run, attempt | Project | Source | `base.jsonl` sha256 | `head.jsonl` sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| 121839456956 | — | run 40398791765 attempt 1 | multi | artifact 12690838057 | `768cae643103aac36409f353edc88cfb6269698c2e4850cb8ae17d6b98c86087` | `cb806a604c91df9149cfee36e5db9849bc57ecd0b2f7523d85fb470b777cd394` |
| 121873437875 | — | run 40398791765 attempt 2 | multi | artifact 12695463632 | `e5d6cd8b477e7276b3730c6acdd257aa37e52e48729a64a6051971261ac59aed` | `11aceae7c0c633667de345cf8647c228fd7aec2d8c5260ddd457e31221dc34e8` |
| 147107889680 | — | run 47956556950 attempt 1 | multi | artifact 16122033518 | `35368c3526f2551a2df3c5f5593b85df09d0652e2978593bb2796f01c383511c` | `7732530525183bd8612ce03e7e34d117721b945167d851aa7aa14877541116b6` |
| 118626773105 | 1 | run 39422515292 attempt 1 | multi | job log | `f29af416a40e0a63a5c0e5c07de47c1c7712f575369f47704971734c736e9d6f` | `791532d4e66364eeb3b9f00f9cc096b466ff82d2d8cef8c7624a72a715d0c19e` |
| 118626773149 | 1 | run 39422515292 attempt 1 | diamond-100 | job log | `a4d8628e7279485d8990da1b9490e87f7ae5e868dd98a67655aa1138c2c06d8c` | `eb44813622f4e03a40b94c9ae2db64cbab047a7ace410a4a85b3c905d8c6dfdf` |
| 118626773211 | 1 | run 39422515292 attempt 1 | diamond-10 | job log | `6eb8a52d01ea91d9ea9fb21ed5ca2e9278308a6b683b53f2a5394a8b5edd7266` | `3150fe292184ae40803afd03f92a65f478950e0af31a92f4897f51c74bd8f004` |
| 118626773233 | 1 | run 39422515292 attempt 1 | fan-1000 | job log | `bc94ca21fc4e80923b5b46df7a577e2dcecb68b66588dfee49080aca4b5de228` | `d21a23bcbf7ad084a957201feca97c739de3c7c28a7f72f2760fb862890c53ac` |
| 118626773418 | 1 | run 39422515292 attempt 1 | chain-1000 | job log | `35d204a77c7af9398d0f4a0f2343f79a17acdaf9e537e23f631f04cff64fe57c` | `17db4f5cc9d5865fe1777a73e334953e875508a66f6565c3874573f4d8f3b10b` |
| 118626773625 | 1 | run 39422515292 attempt 1 | chain-10 | job log | `47e0db78ffa7e752e9088d4150530535da184541b81dede5c264feec4ed8cdde` | `8cc0cd28eb2da542cb22ab7f824c0f414e501ded4638025d19affd03a8dcd2bc` |
| 118626773763 | 1 | run 39422515292 attempt 1 | fan-10 | job log | `e6bacc9514de82fff8f2d017b2bbdd37fb14ec0a6b617835cccfc4548ff06821` | `d0ba32c53e74df3ff182602c49e2287958d3a80bb3ee7f57c48878f97bb4d3bd` |
| 118626773777 | 1 | run 39422515292 attempt 1 | fan-100 | job log | `66dac04e6333d667d2420bd5ead1ed7ca859afbd238a7193270863c9aede676c` | `cd2fe7c859d46534c2ad9d3779e0653cf08093d94bcbb90c7699e055ada039fa` |
| 118626774039 | 1 | run 39422515292 attempt 1 | diamond-1000 | job log | `9e7bc527158e447c1a28724d323c9df5027b8980ca23607b64d1015453711749` | `1306db28d4edffed815390c3d5b476afdd94795ac6691361ada493829483d3e2` |
| 118626774095 | 1 | run 39422515292 attempt 1 | chain-100 | job log | `a40bce531ba1c066adb3153ae692929bfba102f583ab472dc9b6141d39addb6d` | `3592ff882024c25f0b1c6f09c3a4f90308b0f3451bfd1036449b784f314343f8` |
| 118666011569 | 2 | run 39422515292 attempt 2 | fan-1000 | job log | `53fc1062d0192e0f5caa3598f98e1bff38cba45e6a70934786077f69808de3ca` | `f88d72f6740792daf21bf58598fdfc9ddfb5a7bee8e24a6d2af562e74426a127` |
| 118666011691 | 2 | run 39422515292 attempt 2 | diamond-10 | job log | `123f8b47a4111ff0ca34f6cbd689957061923b56297db7a577a255a121697d6e` | `c9a52f6872f3694a24a4336faa204b656a70b0ad888de9d41692a33b426387ca` |
| 118666011695 | 2 | run 39422515292 attempt 2 | fan-10 | job log | `dcb8e272cca510faf73deb8b14b0d0f9ac724a823ebd531eec8153762190ee03` | `33c83470c2c82d69ed47931b4784685078959ed0f471f99fa8e94c101c3d98e6` |
| 118666011936 | 2 | run 39422515292 attempt 2 | multi | job log | `b0d449627d3bd76db79750e8e003d685e7925a164fb276e7ac8ff95574ca00ec` | `228c36723be918086f36378f065f6177c70c410896af5f05f2427cfca2f6e47c` |
| 118666012141 | 2 | run 39422515292 attempt 2 | diamond-1000 | job log | `dd159df1fe598879acde28bd139efc674682bb55775fb689b74b2be32a92709b` | `197e1ad153c5dbc014d3bbb2a3a730637e6b69be460be88514dd16e40948261c` |
| 118666012279 | 2 | run 39422515292 attempt 2 | chain-100 | job log | `b18722afc2d0d647260bb44799a7b149e8bcf624d4986c93fe65845b8074d03a` | `f465bf146be421be60a51bf8547406e56efd95c0cd01f035c751bc606be76749` |
| 118666012359 | 2 | run 39422515292 attempt 2 | diamond-100 | job log | `1e0686166a44eb08cbfafa40a03b0509571fef72f88bba644a5eec0281b523c0` | `e29e88f77547ffe588810a64209b4f93bc54e7a3d7817d667b1de21909854f88` |
| 118666012363 | 2 | run 39422515292 attempt 2 | fan-100 | job log | `4ac0d72021a46651cf76fdbecfeff8923c93c19d1541d84ccd4392428bcade76` | `35389f5f50874597d4e35406df70508e7b2fb103e322faf4ab366750aaafcad5` |
| 118666012372 | 2 | run 39422515292 attempt 2 | chain-10 | job log | `54ce0c26e99a3e8f70e70312f696e92c68f5b600e588199ffb36b699e8e86bde` | `bf0239f1c67b3eb6cb86d707b202e9461b89087c9d65535c6e1f332fbb66d618` |
| 118666012457 | 2 | run 39422515292 attempt 2 | chain-1000 | job log | `281cf54884ef2bb2093cf6c12aaa537e7ada96305800b38726c8ef4c0fe039d5` | `d14e543a197ae82e1d2809fa79fd108f6f91cc21259f2fbc37ef1e26cfd52f75` |
| 118715582942 | 3 | run 39422515292 attempt 3 | diamond-1000 | artifact 12280567971 | `cc0a80439a2bd1c720c8180412f2e59d4108439aab068648e60461bb6b34ad5c` | `b2d8cfbeae0c18d5305344ad96502a4e4c27729cd5e2291d2032ea24763411a3` |
| 118715583096 | 3 | run 39422515292 attempt 3 | chain-100 | artifact 12279105449 | `c6af709d32fb7f1ce5c30ce1cce67fe9addea25ceeccda5036fbb02a55b9114e` | `f8df484564c00d053ffdbb5faca54c09377b8a8ccbe75bfdc1e1c19df3eac803` |
| 118715583101 | 3 | run 39422515292 attempt 3 | fan-100 | artifact 12278366474 | `5c693f4f11be4cdf290ab71fe94682573ec9532f2ba2a85eef389fa60ad0f609` | `54d0e8e0428e8108f8dd3be60aa71bfdd374695ee3ec483e4733364c46efce83` |
| 118715583157 | 3 | run 39422515292 attempt 3 | diamond-100 | artifact 12277524523 | `7d922d602c604aae47b20dde4818f5cab40893d89fbda5dff911436334204492` | `63b212ded1888e8de9cc72e7a5461f913e7b48645e981e6bd092491bf6c28606` |
| 118715583163 | 3 | run 39422515292 attempt 3 | fan-10 | artifact 12279105540 | `d992e398473949ef24a7c61664d9507909c498524e2a76c1f9e9225f438dcd27` | `72026008affe3dfd8ad634776aaf34bba2c7983c2c302d0e41dd351ceb0e8789` |
| 118715583213 | 3 | run 39422515292 attempt 3 | fan-1000 | artifact 12281553393 | `4d77bd5f0032650465e770db84dfc127ae140a71efabf5d190e53309a78997ed` | `c3cb62c959f26cdf6d8a3847f7f7d4ffdd66e12233bb94500bec4ccb900113ac` |
| 118715583214 | 3 | run 39422515292 attempt 3 | multi | artifact 12279537583 | `91190245031e20a25b3c28abb9ea94edb1276fd6bf252a3d86dd7c6c06991e58` | `3cd8b85e300de1790a260b7db1c975209378ba05995cbf880dedda3d3ff8c2ab` |
| 118715583272 | 3 | run 39422515292 attempt 3 | chain-1000 | artifact 12281001998 | `d1b9b44b2e7e3abdbdf3f4168dceffa7037c52fafbda0ce4a3edd9806bf3fb39` | `d5ca7f4c2cf03add3410e2c0d525ef2427e0f6e8125d15056423c78c6ec62495` |
| 118715583444 | 3 | run 39422515292 attempt 3 | diamond-10 | artifact 12277691808 | `ce765764cc27ef7d65ef496bfcd739179e29edc60a2d65226a677f84132a909e` | `f517c03e2960a7b6440ad2c337c2b63f6f65c60e17bf2446990037b31b13cee5` |
| 118715583564 | 3 | run 39422515292 attempt 3 | chain-10 | artifact 12277891541 | `88d3f9640dc91378e11345d21887a1c70fe422c9484a896159ae2e3aac09c270` | `00a80f0c9b759cba3e9c867e85f5df3da0323a9e821552270260d7ee9f7cf8a3` |
| 118755767752 | 4 | run 39459736250 attempt 1 | chain-10 | artifact 12282023986 | `7faac6ae50204aa5621bc68c69a10c67041921853f5f2c0978349d05c957320d` | `740ce34f8c628da69d5af567e1743124560bb6fed1a2059c64c6f753e3aeae45` |
| 118755767787 | 4 | run 39459736250 attempt 1 | diamond-10 | artifact 12283800653 | `f20c2e36f55ada35afd00930b438756a139ee40bd36f6dc5df76a460f86121bc` | `69df4838b6223c88ca77e4331f9fec7de02f414571fdbb6b0c817990e2e873cd` |
| 118755767832 | 4 | run 39459736250 attempt 1 | chain-100 | artifact 12284095776 | `52cae1d8a55452a7f3cfe254ab45577342ee0b933a8554f3c93cdea3fd49b69e` | `76f4dc1726870733d649be079a7a8f768b68ddd4ff735e01422d6234060c8088` |
| 118755767877 | 4 | run 39459736250 attempt 1 | fan-100 | artifact 12284120298 | `2952a41c6649cf11481fe06a6847202d103115c0768e180d55153ff5123d9c0b` | `37f4f046d67cf7f1d8fdf6ea376c47aa1e97a3af961a743be9b364b8a055e55f` |
| 118755767917 | 4 | run 39459736250 attempt 1 | multi | artifact 12282814768 | `164c4453d23e9225a311594fd5f3be83dbfc5769948c864893f9cb8d34ce7e0c` | `631c2746b49eb28fcc3e6d65e7987606e218c3c5469c8933ab7a092e9cc0161b` |
| 118755768027 | 4 | run 39459736250 attempt 1 | diamond-100 | artifact 12283487551 | `279b92fc115b4d70f56d77cba58a37325fb50c929162de399029eab51410bc12` | `f879163c9e293888bc1bfee2408daf9c46aa69dfb066679dbe9b2f9159ebdc7f` |
| 118755768138 | 4 | run 39459736250 attempt 1 | fan-10 | artifact 12282557604 | `6526efe9ae839be4ea28d8ab200d25f67b22df9f2f2c93a62d91631b746fe6bd` | `a4f5e217517ed3a196bd46e509a18594c2c6f4d3eb57ed8fa1f4f93b6bcaca3e` |
| 141651882512 | 5 | run 46359709695 attempt 1 | chain-100 | artifact 15351160753 | `eeb8d85aad38cea26801bfe61ebd1e64ea54cca7d23eefd068610e2fa23308b9` | `33dda9fe045df939a86761b3f72166e9249966092d13c24942b64cf689468667` |
| 141651909359 | 6 | run 46359718445 attempt 1 | chain-100 | artifact 15351305402 | `24b215c60d5679a61f71d5861a6e12e96a7987d13c2ff45c74567b8a76192f47` | `1671a5984328ae2cbb01168379e1d121c5548c8a8859404a6a6346c010c13452` |
| 141651936659 | 7 | run 46359727165 attempt 1 | chain-100 | artifact 15351375346 | `16ecadcd85912a52c0ebcdb02fc6006611eeccf94e7036791ecb0c23f2a1b6ff` | `b419aeb545a55cdf7c61e4b991fadf26b063dd7898485d35eb70dcb5635cfbe7` |
| 141651962348 | 8 | run 46359735550 attempt 1 | chain-100 | artifact 15350467537 | `ef4132e2909a20acd98214c7f8c88fe38ccb500b7608e0af1f0f2cd1111f5153` | `1df2917295da8ae9de1e423ee751a9a706fbc26eeb125b58672ffac26d91d9f3` |
| 141651882842 | 5 | run 46359709695 attempt 1 | chain-1000 | artifact 15353660507 | `79a64fb7701443ecff4620676a38261f245d3bcd922acf099964130d9a4e2a67` | `a64e99c9c807673af9398f0166ca71c6ab2ca86318d4510159bd6efeab921684` |
| 141651909229 | 6 | run 46359718445 attempt 1 | chain-1000 | artifact 15353186967 | `233274d2316d2676f3df12d8b3706cb38b7bacbe7b37ea7067815d894a439db5` | `1ee15e40e8fb272a24c8b400c99db81a1accae6444c182f30eb8671541a283b9` |
| 141651936877 | 7 | run 46359727165 attempt 1 | chain-1000 | artifact 15352979408 | `7ae2cd517bcbc19f05531ffec5f5f2fb63c9700abcb0c76f5c4cf479db3c4ebe` | `1d327b79bd52e530e669e58418529fe95d0410f220e1166f34b50961ddf97d5d` |
| 141651962575 | 8 | run 46359735550 attempt 1 | chain-1000 | artifact 15353505124 | `5431e9301f8b3336f46553b377575d9b087f2570dc815c9df5c370e0b325034c` | `b977ba13331ed8be633b6efb7d472ce5df41c3a351cb3f2d8d8147bc48957d76` |
| 145697629203 | 9 | run 47527639517 attempt 1 | multi | artifact 15935983668 | `8f01fce22e53b3c7d028d2f94283c5784fe0e0c3c0c31497d893dfc725e9938e` | `1a90d1aba8219826b2f33b2609051edf3bcb82b240efc5881c9faacbab9f6fc9` |
| 145706663127 | 10 | run 47530592404 attempt 1 | multi | artifact 15937882561 | `ef606e018f3010a87dcf582b59e36963b459b08b8e653bd3425b00e15d20fbb6` | `9d52f8d5e56fad553a51261ca97a824198f2258f2be514f04b786936d238ae37` |
| 145725283268 | 11 | run 47536582018 attempt 1 | multi | artifact 15939629270 | `5592782ac1a38a84feb473df703b2f7a20b181381452d51140d96135069688e6` | `6fb696796b3a1cb9888e7bb47665827642873eff88a3d97e3abf520541cf2a8b` |
| 145735526105 | 12 | run 47539880056 attempt 1 | multi | artifact 15941373251 | `c54ed6d9eba7223e7252a08afa75292725d7cbb6e2e1b5a1951641ab8d6e2047` | `2591be27ed39e79211042119e6a27c97f91775f08ba9388c338fb1c298de4301` |

To capture a job from its artifact:

```sh
gh api repos/sjawhar/pivot/actions/artifacts/<artifact>/zip > artifact.zip
unzip artifact.zip base.jsonl head.jsonl
gzip -n -9 base.jsonl head.jsonl
```

Samples 1 and 2 are attempts 1 and 2 of run 39422515292. Attempts 2 and 3 of that run ran every
job again, and GitHub kept only the artifacts of attempt 3 (sample 3). Their files are rebuilt from
the rep lines of each job's log (`gh api repos/sjawhar/pivot/actions/jobs/<job>/logs`), which
`run.py` prints with each time to 0.01 s. Each line
`<scenario> <variant> rep=<n> exit=<code> wall=<s>s cpu=<s>s ran=<n> cached=<n> load1=<f> cores=<n> leftover=<n>`
becomes the row `{"scenario", "variant", "rep", "ran", "cached", "wall_s", "cpu_s", "exit_code",
"load1", "cpu_count", "leftover_procs"}`, in the order of the log, with `ran` and `cached` null
where the line reads `None`. Each side of each scenario has 48 such lines.
