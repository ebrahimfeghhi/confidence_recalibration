#!/bin/bash
# EXACT argv of pid 246369, dumped from /proc at 2026-12-03 1:06 PM EST, NOT retyped.
# Paused to free card 4 for the cross-blueprint pilot. Relaunch verbatim to resume;
# rediffuse_batch skips units whose npz already exists, so nothing is recomputed.
cd /home/ebrahim/confidence_recalibration/extra_training
exec /home/ebrahim/Protenix/.venv/bin/python \
-I \
run_logging/rediffuse_batch.py \
--fold \
training/fold \
--indices \
training/prep/all857_indices.csv \
--bio-dir \
training/prep/job_bioassembly \
--mmcif-dir \
training/prep/job_cifs \
--roles \
training/fold/chain_roles_all.csv \
--pool-csv \
training/combined/pool.csv \
--out-dir \
training/fold/poses_pinned2 \
--scores-out \
training/fold/poses_pinned2/results_pinned2.csv \
--nsample \
10 \
--sample-base \
205 \
--seed-base \
555001 \
--pin-noise \
--min-seeds \
15 \
--max-seeds \
15 \
--only \
9g13,7a4y,8b8i,4w2q,9hzj,9hzk,8h3c,9ezi,8s6k,5npj,2p42,8dzv,9ezw,9djw,8yaf,8k33,9bn7,9bns,3k74,4w6x,8k3a,9fzc,4hep,8rwf,9fzd,5dmj,6ba5,6sge,5dfw,2vyr,6j5f,9vx3,8jyq,5xcv,7a6o,9iut,8hbj,7s2r,9xzx,4tvs,9i5n,32nz,8zre,8cz8,21en,1g6v,7th2,8tea,9npt,9nsd,5lwf,7zkw,9ulp,6z6v,7zk1,8yj8,5vxk,9pkf,1mhp,6fy3,1kb9,9pkc,4y7m,6zg3,8rmo,8s73,3g5v,9pkv,5gir,8f7z,8g8n,3iet,3qg6,7s4g,9e7l,3u0t,6obd,7fgr,9fzq,4yr6,7nw3,8s6v,8xs1,2gsi,3g5y,2y6s,7t86,9ull,2v17,4tuk,1qkz,1uwx,4o51,7k75,7lki,7rpu,8ds7,8us8,9mq0,3eyf,7sjp,7u8c,9p4c,1ejo,4j8r,8dgw,5mp1,9pwn,4lkx,7o2z,7y3j,8eli,8h8q,9nw6,1a3r,1f90,5ea0,6vjt,7yzj,9nw4,4p3c,8ib1,9lrh,9nw7,9nw8,9nw9,6zvf,8bbh,8y0q,8y0r,9f1i,12qd,2brr,4zto,9hng,7rt9,7rm0,3o41,7k7i,2oqj,3efd,7rly,9z3b,1fpt,9e3l,12qc,5jz7,9bia,9ulm,2igf,2osl,6dca,12qa,9blx,8vwe,3h0t,5epm,9l8z,5e7f,6plh,6h3u,9cqa,8qz6,8qz7,8pnu,8pnv,7sk7,7t8w,9cqb,6s3d,35uj,4okv,9cq8,7pa7,5wk3,8vra,8vr9,9cql,9d72,9yio,7w71,13bf,6ddr,9yxv,9f91,8dfg,8dfh,5m94,7uia,7yru,4xhj,7s13,8r9z,1wej,3g6d,3nh7,7uie,7uvf,4hwb,6bfs,3b9k,6cw3,7sbd,7joo,7qia,4n9g,6otc,9osx,9slq,5c0n,8dcn,6xxv,6ikm,8pww,9dh2,7zmv,7zmm,8der,4ot1,1nsn,5bo1,5uea,8jkf,8jqn,8jqs,1i9r,8jkh,8y3u,4g6m,9ejz,9x61,8ds5,9awe,8ag1,9vaw,9b2c,1v7n,9x5w,4ypg,9x5x,9lbw,3hi6,4cni,8tnn,8yx9,3bsz,9oar,4g7y,9mic,9oaq,9oas,6lyn,9cfa,4dkf,7n0a,8ez8,8ez3,8ez7,10fj,5l0q,7uds,7e72,7xy8,3q3g,8w9j,4hc1,29on,8r9y,9vl2,6ktr,7kq7,8eed,7rnn,8dww,5h35,8jgb,2bse,6pi7,7sfw,8dwo,9clp,6oq7,9ba0,5lsp,9gvn,9yts,9mpz,8t7a,6jhs,8e6k,9lsi,6wmw,5vob,9qqe,8u1q,6umg,7sk4,8tui,8tfh,7sk8,9md3,9md6,9o3d,7kzz,9iar,9md5,8sau,9msc,8w0y,9dpc,8gat,9zb5,4np4,5e8e,6vx4,9cyf,6hga,8vy9,9me5,8saw,8sb2,9cyi,9j3n,9o4p,7tr4,9cye,8fja,9cct,9o4q,9ccs,9cyh,3ru8,7stf,9ytd,9vso,8y3h,8y3k,9r19,8g3v,8g3q,8g3r,8thz,8g30,8g3n,8g3p,8g3z,9js7,7ahu,9rmk,9pix,7yix,6gv4,8znz,5mhr,6i8g,3liz,6ey6,7ley,3ldb,8cdd,9wsv,8cz5,4ag4,8ulf,8p12,7quh,7wsi,9e60,8y4w,8y4x,7dm2,7zyi,8xcd,9hud,8tq9,5usf,9mi6,8tq5,9hls,9e89,6s3t,6gv1,8hrx,8hry,8rqf,8ee8,8zyt,8ja5,9iz9,9q26,8ebp,9qto,3gi8,7p2d,6ww5,8hs2,9qt3,9ctu,9shd,8ce4,8ci1,9t5z,9fg1,7t0w,8k3c,8jqm,9vb4,8w2e,8yvm,8zyx,9kod,8vgl,8vgm,5mwn,8u4q,8v91,3g6j,8tnt,3rhw,9yq6,9lsj,7ugq,8e6j,9j4c,8v9d,8wnp,9oqd,8yvl,9md2,9md4,9p4f,8ut2,9o4o,9o4n,8jn1,8jn4,9owf
