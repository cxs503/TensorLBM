#!/usr/bin/env python3
"""Reproduce and verify the real-scalar contract for GEMM collision rates.

The before phase captures the legacy behaviour of ``differentiable_step_gemm``
for complex and boolean 0-dim rate tensors.  The after phase requires every
such input to fail closed with ``ValueError`` and no warning, while preserving
the forward bytes and active gradients of valid real scalar rates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path
from typing import Any

import torch

from tensorlbm.gemm_step import differentiable_step_gemm

TASK_KEY = "theme-adapp-1229-2235-69"
SCHEMA = "tensorlbm.adapp.collision-rate-contract/v1"
_BEFORE_JSON = (
    '{"schema":"tensorlbm.adapp.collision-rate-contract/v1","task_key":"theme-adapp-1229-2235-69","proven'
    'ance":{"task_key":"theme-adapp-1229-2235-69","python_version":"3.11.6","torch_version":"2.7.1","devi'
    'ce":"cpu","source_sha256":"4605c14d0e1fd25cee63c12341fee3b84d6221acc9e2eee4e066a06c60f9d9bb","script'
    '_sha256":"30dd1fd296e5e9a808aa0a3abba22ca399327b3d7848d877cc362a228046866e","state_sha256":"ca42e2f8'
    '7f762d3efdc1e08b5e6f37026705ccc447cc978fa9a7b82adc63595b","probe_sha256":"a625303ef87e5f5397532dd153'
    'e278a0e1b6e9c607ba3c14c3666958aebf101e","seed":223569,"shape":[19,2,3,4],"tau":0.8},"thresholds":{"i'
    'nvalid_cases":21,"valid_cases":35,"after_warning_count":0,"after_value_error_count":21,"valid_hash_m'
    'ismatches":0},"phase":"before","invalid":[{"collision":"mrt","key":"s_e","dtype":"complex64","raised'
    '":null,"message":null,"output_dtype":"float64","output_finite":true,"warning_count":1,"warning_categ'
    'ories":["UserWarning"]},{"collision":"mrt","key":"s_e","dtype":"complex128","raised":null,"message":'
    'null,"output_dtype":"float64","output_finite":true,"warning_count":0,"warning_categories":[]},{"coll'
    'ision":"mrt","key":"s_e","dtype":"bool","raised":null,"message":null,"output_dtype":"float64","outpu'
    't_finite":true,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_eps","dtype":"'
    'complex64","raised":null,"message":null,"output_dtype":"float64","output_finite":true,"warning_count'
    '":0,"warning_categories":[]},{"collision":"mrt","key":"s_eps","dtype":"complex128","raised":null,"me'
    'ssage":null,"output_dtype":"float64","output_finite":true,"warning_count":0,"warning_categories":[]}'
    ',{"collision":"mrt","key":"s_eps","dtype":"bool","raised":null,"message":null,"output_dtype":"float6'
    '4","output_finite":true,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_q","d'
    'type":"complex64","raised":null,"message":null,"output_dtype":"float64","output_finite":true,"warnin'
    'g_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_q","dtype":"complex128","raised":nul'
    'l,"message":null,"output_dtype":"float64","output_finite":true,"warning_count":0,"warning_categories'
    '":[]},{"collision":"mrt","key":"s_q","dtype":"bool","raised":null,"message":null,"output_dtype":"flo'
    'at64","output_finite":true,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_pi'
    '","dtype":"complex64","raised":null,"message":null,"output_dtype":"float64","output_finite":true,"wa'
    'rning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_pi","dtype":"complex128","raised'
    '":null,"message":null,"output_dtype":"float64","output_finite":true,"warning_count":0,"warning_categ'
    'ories":[]},{"collision":"mrt","key":"s_pi","dtype":"bool","raised":null,"message":null,"output_dtype'
    '":"float64","output_finite":true,"warning_count":0,"warning_categories":[]},{"collision":"cumulant",'
    '"key":"omega_b","dtype":"complex64","raised":null,"message":null,"output_dtype":"complex128","output'
    '_finite":true,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_b","dt'
    'ype":"complex128","raised":null,"message":null,"output_dtype":"complex128","output_finite":true,"war'
    'ning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_b","dtype":"bool","raise'
    'd":"RuntimeError","message":"Subtraction, the `-` operator, with a bool tensor is not supported. If '
    'you are trying to invert a mask, use the `~` or `logical_not()` operator instead.","output_dtype":nu'
    'll,"output_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"om'
    'ega_odd","dtype":"complex64","raised":null,"message":null,"output_dtype":"float64","output_finite":t'
    'rue,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_odd","dtype":"co'
    'mplex128","raised":null,"message":null,"output_dtype":"float64","output_finite":true,"warning_count"'
    ':0,"warning_categories":[]},{"collision":"cumulant","key":"omega_odd","dtype":"bool","raised":null,"'
    'message":null,"output_dtype":"float64","output_finite":true,"warning_count":0,"warning_categories":['
    ']},{"collision":"cumulant","key":"omega_even","dtype":"complex64","raised":null,"message":null,"outp'
    'ut_dtype":"complex128","output_finite":true,"warning_count":0,"warning_categories":[]},{"collision":'
    '"cumulant","key":"omega_even","dtype":"complex128","raised":null,"message":null,"output_dtype":"comp'
    'lex128","output_finite":true,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key'
    '":"omega_even","dtype":"bool","raised":"RuntimeError","message":"Subtraction, the `-` operator, with'
    ' a bool tensor is not supported. If you are trying to invert a mask, use the `~` or `logical_not()` '
    'operator instead.","output_dtype":null,"output_finite":null,"warning_count":0,"warning_categories":['
    ']}],"valid":[{"collision":"mrt","key":"s_e","dtype":"int64","output_dtype":"float64","output_finite"'
    ':true,"output_sha256":"1282e150e5526f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87","gradient_s'
    'tate":"not_applicable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},'
    '{"collision":"mrt","key":"s_e","dtype":"float16","output_dtype":"float64","output_finite":true,"outp'
    'ut_sha256":"1282e150e5526f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87","gradient_state":"acti'
    've","gradient_dtype":"float16","gradient_scalar":1.32421875,"gradient_sha256":"7c84a9e7af5fd1bfb8809'
    '82d3792d84ff061149a3557384cb8d8ff1467a8d916"},{"collision":"mrt","key":"s_e","dtype":"bfloat16","out'
    'put_dtype":"float64","output_finite":true,"output_sha256":"1282e150e5526f3e854ce269fcdf6c6a17856c78b'
    '9256a6d0ddaa932a6a2dc87","gradient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":1.3'
    '28125,"gradient_sha256":"f62dec037e3b9b1dabfbe5fbde6c0e1e6670ec202cd5e2ca945135152e0a9cff"},{"collis'
    'ion":"mrt","key":"s_e","dtype":"float32","output_dtype":"float64","output_finite":true,"output_sha25'
    '6":"1282e150e5526f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87","gradient_state":"active","gra'
    'dient_dtype":"float32","gradient_scalar":1.3234926462173462,"gradient_sha256":"cf1625079f42eaf592582'
    '1070bd7a4a8a38d1dc06f63eb47f5998d7e75e33f97"},{"collision":"mrt","key":"s_e","dtype":"float64","outp'
    'ut_dtype":"float64","output_finite":true,"output_sha256":"1282e150e5526f3e854ce269fcdf6c6a17856c78b9'
    '256a6d0ddaa932a6a2dc87","gradient_state":"active","gradient_dtype":"float64","gradient_scalar":1.323'
    '4926880894686,"gradient_sha256":"7a1f1dcc9a74da95fde2179bcb65c7e2d57ff82708d701abdbb9c2bf5b161491"},'
    '{"collision":"mrt","key":"s_eps","dtype":"int64","output_dtype":"float64","output_finite":true,"outp'
    'ut_sha256":"db00e315481c67d6c5850a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","gradient_state":"not_'
    'applicable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision'
    '":"mrt","key":"s_eps","dtype":"float16","output_dtype":"float64","output_finite":true,"output_sha256'
    '":"db00e315481c67d6c5850a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","gradient_state":"active","grad'
    'ient_dtype":"float16","gradient_scalar":-1.30859375,"gradient_sha256":"f65aef3e8bc7067c90133399cf272'
    '39891cf8072be7520b08b445622b139bfe8"},{"collision":"mrt","key":"s_eps","dtype":"bfloat16","output_dt'
    'ype":"float64","output_finite":true,"output_sha256":"db00e315481c67d6c5850a32b6dffbfa2c311c9cf44ed0d'
    'cc3fbb9370b2cfce1","gradient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":-1.304687'
    '5,"gradient_sha256":"ff63b6cf18cad33f6b5a9b9d00aeac683314e60ec6cc665c621e3aecaedb5ff1"},{"collision"'
    ':"mrt","key":"s_eps","dtype":"float32","output_dtype":"float64","output_finite":true,"output_sha256"'
    ':"db00e315481c67d6c5850a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","gradient_state":"active","gradi'
    'ent_dtype":"float32","gradient_scalar":-1.308286190032959,"gradient_sha256":"c71da15eb1317712a2dfccd'
    '91e0e6e4c011df240f9c3501299c6777b3edf2a33"},{"collision":"mrt","key":"s_eps","dtype":"float64","outp'
    'ut_dtype":"float64","output_finite":true,"output_sha256":"db00e315481c67d6c5850a32b6dffbfa2c311c9cf4'
    '4ed0dcc3fbb9370b2cfce1","gradient_state":"active","gradient_dtype":"float64","gradient_scalar":-1.30'
    '82862237110127,"gradient_sha256":"534f172df29305d9f422d1323128c235eb862b2377acd3d082388954e2a87618"}'
    ',{"collision":"mrt","key":"s_q","dtype":"int64","output_dtype":"float64","output_finite":true,"outpu'
    't_sha256":"6cd34497ec670a757dd3e19e5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradient_state":"not_a'
    'pplicable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision"'
    ':"mrt","key":"s_q","dtype":"float16","output_dtype":"float64","output_finite":true,"output_sha256":"'
    '6cd34497ec670a757dd3e19e5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradient_state":"active","gradien'
    't_dtype":"float16","gradient_scalar":0.45458984375,"gradient_sha256":"d96b6ec75f4e3593b03024bae31461'
    '86e9a2fe18c5447874c39d533b2ebcd744"},{"collision":"mrt","key":"s_q","dtype":"bfloat16","output_dtype'
    '":"float64","output_finite":true,"output_sha256":"6cd34497ec670a757dd3e19e5fff35eee4caeb29edb5d41854'
    'f0d71f74a1364e","gradient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":0.453125,"gr'
    'adient_sha256":"df27294ce80b76db75b48feaf831bcc514cae9957e93044fd2645026995acd13"},{"collision":"mrt'
    '","key":"s_q","dtype":"float32","output_dtype":"float64","output_finite":true,"output_sha256":"6cd34'
    '497ec670a757dd3e19e5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradient_state":"active","gradient_dty'
    'pe":"float32","gradient_scalar":0.45443838834762573,"gradient_sha256":"47aae458da0f85db924bae7f387bc'
    'd67f24b4fc4bd873568c42cad791a143702"},{"collision":"mrt","key":"s_q","dtype":"float64","output_dtype'
    '":"float64","output_finite":true,"output_sha256":"6cd34497ec670a757dd3e19e5fff35eee4caeb29edb5d41854'
    'f0d71f74a1364e","gradient_state":"active","gradient_dtype":"float64","gradient_scalar":0.45443837572'
    '032897,"gradient_sha256":"296c2b8dd3aa4ac2d19f72dd509307223e664441c533e12d0ef74a47baff9b9c"},{"colli'
    'sion":"mrt","key":"s_pi","dtype":"int64","output_dtype":"float64","output_finite":true,"output_sha25'
    '6":"7a20aa71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f31a7938f8954b442","gradient_state":"not_applicab'
    'le_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"mrt",'
    '"key":"s_pi","dtype":"float16","output_dtype":"float64","output_finite":true,"output_sha256":"7a20aa'
    '71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f31a7938f8954b442","gradient_state":"active","gradient_dtyp'
    'e":"float16","gradient_scalar":0.05828857421875,"gradient_sha256":"839949698a4b88cde675e13771452a1fd'
    '5ea4623f0f9641a5cc88c84f8699b1a"},{"collision":"mrt","key":"s_pi","dtype":"bfloat16","output_dtype":'
    '"float64","output_finite":true,"output_sha256":"7a20aa71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f31a7'
    '938f8954b442","gradient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":0.05859375,"gr'
    'adient_sha256":"12c2e7f36295db8c9cc47f91c9c2337c4c6e42eff8c9c8bc8bf2cd83eb8281d1"},{"collision":"mrt'
    '","key":"s_pi","dtype":"float32","output_dtype":"float64","output_finite":true,"output_sha256":"7a20'
    'aa71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f31a7938f8954b442","gradient_state":"active","gradient_dt'
    'ype":"float32","gradient_scalar":0.05831282585859299,"gradient_sha256":"7ec9f6d9f77471f96685b7b3da54'
    '4ddca9aec64b946dc398ebd93b7884ba29a1"},{"collision":"mrt","key":"s_pi","dtype":"float64","output_dty'
    'pe":"float64","output_finite":true,"output_sha256":"7a20aa71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f'
    '31a7938f8954b442","gradient_state":"active","gradient_dtype":"float64","gradient_scalar":0.058312827'
    '21642349,"gradient_sha256":"9d8b9c3bfbc410de08e486ff5014525f1faa600b54766551d4bd7b46c6b7ff2b"},{"col'
    'lision":"cumulant","key":"omega_b","dtype":"int64","output_dtype":"float64","output_finite":true,"ou'
    'tput_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"no'
    't_applicable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collisi'
    'on":"cumulant","key":"omega_b","dtype":"float16","output_dtype":"float64","output_finite":true,"outp'
    'ut_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"acti'
    've","gradient_dtype":"float16","gradient_scalar":-0.177490234375,"gradient_sha256":"3a0560f4c097fe97'
    '6a520b973011acab59b28ff7557063373e58f6fd67c59e1d"},{"collision":"cumulant","key":"omega_b","dtype":"'
    'bfloat16","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd5'
    '9221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dtype":"bfloat16","gradie'
    'nt_scalar":-0.177734375,"gradient_sha256":"9ed05d7fe51599eda3290d5b96fc656fb8b180d5814c6f94884b4c56a'
    'ef07e51"},{"collision":"cumulant","key":"omega_b","dtype":"float32","output_dtype":"float64","output'
    '_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gr'
    'adient_state":"active","gradient_dtype":"float32","gradient_scalar":-0.17756962776184082,"gradient_s'
    'ha256":"f62422906de91b87ceb02deac46c411bb536a135851f04dfd1a8440470616ea9"},{"collision":"cumulant","'
    'key":"omega_b","dtype":"float64","output_dtype":"float64","output_finite":true,"output_sha256":"e6f8'
    '1bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dt'
    'ype":"float64","gradient_scalar":-0.1775696251322555,"gradient_sha256":"39fa048fb7457a561d2453f7bca1'
    '7f35373313e0a28845872be274c6304491b3"},{"collision":"cumulant","key":"omega_odd","dtype":"int64","ou'
    'tput_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1b'
    'dd05c105ec764bec1331bcb2","gradient_state":"not_applicable_integer","gradient_dtype":null,"gradient_'
    'scalar":null,"gradient_sha256":null},{"collision":"cumulant","key":"omega_odd","dtype":"float16","ou'
    'tput_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1b'
    'dd05c105ec764bec1331bcb2","gradient_state":"inert_parameter","gradient_dtype":null,"gradient_scalar"'
    ':null,"gradient_sha256":null},{"collision":"cumulant","key":"omega_odd","dtype":"bfloat16","output_d'
    'type":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c1'
    '05ec764bec1331bcb2","gradient_state":"inert_parameter","gradient_dtype":null,"gradient_scalar":null,'
    '"gradient_sha256":null},{"collision":"cumulant","key":"omega_odd","dtype":"float32","output_dtype":"'
    'float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764'
    'bec1331bcb2","gradient_state":"inert_parameter","gradient_dtype":null,"gradient_scalar":null,"gradie'
    'nt_sha256":null},{"collision":"cumulant","key":"omega_odd","dtype":"float64","output_dtype":"float64'
    '","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331'
    'bcb2","gradient_state":"inert_parameter","gradient_dtype":null,"gradient_scalar":null,"gradient_sha2'
    '56":null},{"collision":"cumulant","key":"omega_even","dtype":"int64","output_dtype":"float64","outpu'
    't_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","g'
    'radient_state":"not_applicable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha25'
    '6":null},{"collision":"cumulant","key":"omega_even","dtype":"float16","output_dtype":"float64","outp'
    'ut_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","'
    'gradient_state":"active","gradient_dtype":"float16","gradient_scalar":0.595703125,"gradient_sha256":'
    '"756abbe3af97e96c5692f39b3dffd9431c1a91f2f7ab772575340378855a9550"},{"collision":"cumulant","key":"o'
    'mega_even","dtype":"bfloat16","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81bb'
    'ba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dtype'
    '":"bfloat16","gradient_scalar":0.59765625,"gradient_sha256":"fcb88a86bd66b49043eaad66ee6faffa346808e'
    '00ffb7444b64b5cc7e6683ab2"},{"collision":"cumulant","key":"omega_even","dtype":"float32","output_dty'
    'pe":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105'
    'ec764bec1331bcb2","gradient_state":"active","gradient_dtype":"float32","gradient_scalar":0.595807433'
    '1283569,"gradient_sha256":"a2a6ce6d874f0121859290c9dfddeeb3e6f9d1abe127f0086560d9311dc1d27c"},{"coll'
    'ision":"cumulant","key":"omega_even","dtype":"float64","output_dtype":"float64","output_finite":true'
    ',"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state"'
    ':"active","gradient_dtype":"float64","gradient_scalar":0.5958074551959438,"gradient_sha256":"37fe18b'
    'c00b8f4c1a801651aa822ee6a3102cbc51857875a13b37e26e4a94d3c"}],"summary":{"invalid_cases":21,"accepted'
    '_invalid":19,"runtime_errors":2,"mrt_complex64_warning":true,"mrt_complex128_silent_accept":true,"cu'
    'mulant_complex_output":true,"valid_cases":35,"reproduced":true}}'
)

_AFTER_JSON = (
    '{"schema":"tensorlbm.adapp.collision-rate-contract/v1","task_key":"theme-adapp-1229-2235-69","proven'
    'ance":{"task_key":"theme-adapp-1229-2235-69","python_version":"3.11.6","torch_version":"2.7.1","devi'
    'ce":"cpu","source_sha256":"0a173f2a77252e477819dc91fb94b07f0d77462a8dc2699246d792924cf998e6","script'
    '_sha256":"7c6872a84017148d20c501d060bb0ccc15425b886dc24eaf48f23a1ba689b1a9","state_sha256":"ca42e2f8'
    '7f762d3efdc1e08b5e6f37026705ccc447cc978fa9a7b82adc63595b","probe_sha256":"a625303ef87e5f5397532dd153'
    'e278a0e1b6e9c607ba3c14c3666958aebf101e","seed":223569,"shape":[19,2,3,4],"tau":0.8},"thresholds":{"i'
    'nvalid_cases":21,"valid_cases":35,"after_warning_count":0,"after_value_error_count":21,"valid_hash_m'
    'ismatches":0,"gradient_fd_cases":2,"gradient_fd_limit":1e-06},"phase":"after","invalid":[{"collision'
    '":"mrt","key":"s_e","dtype":"complex64","raised":"ValueError","message":"s_e must be real-valued","o'
    'utput_dtype":null,"output_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"mrt"'
    ',"key":"s_e","dtype":"complex128","raised":"ValueError","message":"s_e must be real-valued","output_'
    'dtype":null,"output_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key"'
    ':"s_e","dtype":"bool","raised":"ValueError","message":"s_e must be real-valued","output_dtype":null,'
    '"output_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_eps","dt'
    'ype":"complex64","raised":"ValueError","message":"s_eps must be real-valued","output_dtype":null,"ou'
    'tput_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_eps","dtype'
    '":"complex128","raised":"ValueError","message":"s_eps must be real-valued","output_dtype":null,"outp'
    'ut_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_eps","dtype":'
    '"bool","raised":"ValueError","message":"s_eps must be real-valued","output_dtype":null,"output_finit'
    'e":null,"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_q","dtype":"complex64'
    '","raised":"ValueError","message":"s_q must be real-valued","output_dtype":null,"output_finite":null'
    ',"warning_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_q","dtype":"complex128","rai'
    'sed":"ValueError","message":"s_q must be real-valued","output_dtype":null,"output_finite":null,"warn'
    'ing_count":0,"warning_categories":[]},{"collision":"mrt","key":"s_q","dtype":"bool","raised":"ValueE'
    'rror","message":"s_q must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0'
    ',"warning_categories":[]},{"collision":"mrt","key":"s_pi","dtype":"complex64","raised":"ValueError",'
    '"message":"s_pi must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0,"war'
    'ning_categories":[]},{"collision":"mrt","key":"s_pi","dtype":"complex128","raised":"ValueError","mes'
    'sage":"s_pi must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0,"warning'
    '_categories":[]},{"collision":"mrt","key":"s_pi","dtype":"bool","raised":"ValueError","message":"s_p'
    'i must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0,"warning_categorie'
    's":[]},{"collision":"cumulant","key":"omega_b","dtype":"complex64","raised":"ValueError","message":"'
    'omega_b must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0,"warning_cat'
    'egories":[]},{"collision":"cumulant","key":"omega_b","dtype":"complex128","raised":"ValueError","mes'
    'sage":"omega_b must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0,"warn'
    'ing_categories":[]},{"collision":"cumulant","key":"omega_b","dtype":"bool","raised":"ValueError","me'
    'ssage":"omega_b must be real-valued","output_dtype":null,"output_finite":null,"warning_count":0,"war'
    'ning_categories":[]},{"collision":"cumulant","key":"omega_odd","dtype":"complex64","raised":"ValueEr'
    'ror","message":"omega_odd must be real-valued","output_dtype":null,"output_finite":null,"warning_cou'
    'nt":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_odd","dtype":"complex128","raise'
    'd":"ValueError","message":"omega_odd must be real-valued","output_dtype":null,"output_finite":null,"'
    'warning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_odd","dtype":"bool","'
    'raised":"ValueError","message":"omega_odd must be real-valued","output_dtype":null,"output_finite":n'
    'ull,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_even","dtype":"c'
    'omplex64","raised":"ValueError","message":"omega_even must be real-valued","output_dtype":null,"outp'
    'ut_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key":"omega_even'
    '","dtype":"complex128","raised":"ValueError","message":"omega_even must be real-valued","output_dtyp'
    'e":null,"output_finite":null,"warning_count":0,"warning_categories":[]},{"collision":"cumulant","key'
    '":"omega_even","dtype":"bool","raised":"ValueError","message":"omega_even must be real-valued","outp'
    'ut_dtype":null,"output_finite":null,"warning_count":0,"warning_categories":[]}],"valid":[{"collision'
    '":"mrt","key":"s_e","dtype":"int64","output_dtype":"float64","output_finite":true,"output_sha256":"1'
    '282e150e5526f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87","gradient_state":"not_applicable_in'
    'teger","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"mrt","key"'
    ':"s_e","dtype":"float16","output_dtype":"float64","output_finite":true,"output_sha256":"1282e150e552'
    '6f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87","gradient_state":"active","gradient_dtype":"fl'
    'oat16","gradient_scalar":1.32421875,"gradient_sha256":"7c84a9e7af5fd1bfb880982d3792d84ff061149a35573'
    '84cb8d8ff1467a8d916"},{"collision":"mrt","key":"s_e","dtype":"bfloat16","output_dtype":"float64","ou'
    'tput_finite":true,"output_sha256":"1282e150e5526f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87"'
    ',"gradient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":1.328125,"gradient_sha256":'
    '"f62dec037e3b9b1dabfbe5fbde6c0e1e6670ec202cd5e2ca945135152e0a9cff"},{"collision":"mrt","key":"s_e","'
    'dtype":"float32","output_dtype":"float64","output_finite":true,"output_sha256":"1282e150e5526f3e854c'
    'e269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87","gradient_state":"active","gradient_dtype":"float32","'
    'gradient_scalar":1.3234926462173462,"gradient_sha256":"cf1625079f42eaf5925821070bd7a4a8a38d1dc06f63e'
    'b47f5998d7e75e33f97"},{"collision":"mrt","key":"s_e","dtype":"float64","output_dtype":"float64","out'
    'put_finite":true,"output_sha256":"1282e150e5526f3e854ce269fcdf6c6a17856c78b9256a6d0ddaa932a6a2dc87",'
    '"gradient_state":"active","gradient_dtype":"float64","gradient_scalar":1.3234926880894686,"gradient_'
    'sha256":"7a1f1dcc9a74da95fde2179bcb65c7e2d57ff82708d701abdbb9c2bf5b161491"},{"collision":"mrt","key"'
    ':"s_eps","dtype":"int64","output_dtype":"float64","output_finite":true,"output_sha256":"db00e315481c'
    '67d6c5850a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","gradient_state":"not_applicable_integer","gra'
    'dient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"mrt","key":"s_eps","d'
    'type":"float16","output_dtype":"float64","output_finite":true,"output_sha256":"db00e315481c67d6c5850'
    'a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","gradient_state":"active","gradient_dtype":"float16","g'
    'radient_scalar":-1.30859375,"gradient_sha256":"f65aef3e8bc7067c90133399cf27239891cf8072be7520b08b445'
    '622b139bfe8"},{"collision":"mrt","key":"s_eps","dtype":"bfloat16","output_dtype":"float64","output_f'
    'inite":true,"output_sha256":"db00e315481c67d6c5850a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","grad'
    'ient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":-1.3046875,"gradient_sha256":"ff6'
    '3b6cf18cad33f6b5a9b9d00aeac683314e60ec6cc665c621e3aecaedb5ff1"},{"collision":"mrt","key":"s_eps","dt'
    'ype":"float32","output_dtype":"float64","output_finite":true,"output_sha256":"db00e315481c67d6c5850a'
    '32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1","gradient_state":"active","gradient_dtype":"float32","gr'
    'adient_scalar":-1.308286190032959,"gradient_sha256":"c71da15eb1317712a2dfccd91e0e6e4c011df240f9c3501'
    '299c6777b3edf2a33"},{"collision":"mrt","key":"s_eps","dtype":"float64","output_dtype":"float64","out'
    'put_finite":true,"output_sha256":"db00e315481c67d6c5850a32b6dffbfa2c311c9cf44ed0dcc3fbb9370b2cfce1",'
    '"gradient_state":"active","gradient_dtype":"float64","gradient_scalar":-1.3082862237110127,"gradient'
    '_sha256":"534f172df29305d9f422d1323128c235eb862b2377acd3d082388954e2a87618"},{"collision":"mrt","key'
    '":"s_q","dtype":"int64","output_dtype":"float64","output_finite":true,"output_sha256":"6cd34497ec670'
    'a757dd3e19e5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradient_state":"not_applicable_integer","grad'
    'ient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"mrt","key":"s_q","dtyp'
    'e":"float16","output_dtype":"float64","output_finite":true,"output_sha256":"6cd34497ec670a757dd3e19e'
    '5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradient_state":"active","gradient_dtype":"float16","grad'
    'ient_scalar":0.45458984375,"gradient_sha256":"d96b6ec75f4e3593b03024bae3146186e9a2fe18c5447874c39d53'
    '3b2ebcd744"},{"collision":"mrt","key":"s_q","dtype":"bfloat16","output_dtype":"float64","output_fini'
    'te":true,"output_sha256":"6cd34497ec670a757dd3e19e5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradien'
    't_state":"active","gradient_dtype":"bfloat16","gradient_scalar":0.453125,"gradient_sha256":"df27294c'
    'e80b76db75b48feaf831bcc514cae9957e93044fd2645026995acd13"},{"collision":"mrt","key":"s_q","dtype":"f'
    'loat32","output_dtype":"float64","output_finite":true,"output_sha256":"6cd34497ec670a757dd3e19e5fff3'
    '5eee4caeb29edb5d41854f0d71f74a1364e","gradient_state":"active","gradient_dtype":"float32","gradient_'
    'scalar":0.45443838834762573,"gradient_sha256":"47aae458da0f85db924bae7f387bcd67f24b4fc4bd873568c42ca'
    'd791a143702"},{"collision":"mrt","key":"s_q","dtype":"float64","output_dtype":"float64","output_fini'
    'te":true,"output_sha256":"6cd34497ec670a757dd3e19e5fff35eee4caeb29edb5d41854f0d71f74a1364e","gradien'
    't_state":"active","gradient_dtype":"float64","gradient_scalar":0.45443837572032897,"gradient_sha256"'
    ':"296c2b8dd3aa4ac2d19f72dd509307223e664441c533e12d0ef74a47baff9b9c"},{"collision":"mrt","key":"s_pi"'
    ',"dtype":"int64","output_dtype":"float64","output_finite":true,"output_sha256":"7a20aa71a7a9f36b4ae8'
    '92918604bb7fddaff2cbf0a47d0f31a7938f8954b442","gradient_state":"not_applicable_integer","gradient_dt'
    'ype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"mrt","key":"s_pi","dtype":"fl'
    'oat16","output_dtype":"float64","output_finite":true,"output_sha256":"7a20aa71a7a9f36b4ae892918604bb'
    '7fddaff2cbf0a47d0f31a7938f8954b442","gradient_state":"active","gradient_dtype":"float16","gradient_s'
    'calar":0.05828857421875,"gradient_sha256":"839949698a4b88cde675e13771452a1fd5ea4623f0f9641a5cc88c84f'
    '8699b1a"},{"collision":"mrt","key":"s_pi","dtype":"bfloat16","output_dtype":"float64","output_finite'
    '":true,"output_sha256":"7a20aa71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f31a7938f8954b442","gradient_'
    'state":"active","gradient_dtype":"bfloat16","gradient_scalar":0.05859375,"gradient_sha256":"12c2e7f3'
    '6295db8c9cc47f91c9c2337c4c6e42eff8c9c8bc8bf2cd83eb8281d1"},{"collision":"mrt","key":"s_pi","dtype":"'
    'float32","output_dtype":"float64","output_finite":true,"output_sha256":"7a20aa71a7a9f36b4ae892918604'
    'bb7fddaff2cbf0a47d0f31a7938f8954b442","gradient_state":"active","gradient_dtype":"float32","gradient'
    '_scalar":0.05831282585859299,"gradient_sha256":"7ec9f6d9f77471f96685b7b3da544ddca9aec64b946dc398ebd9'
    '3b7884ba29a1"},{"collision":"mrt","key":"s_pi","dtype":"float64","output_dtype":"float64","output_fi'
    'nite":true,"output_sha256":"7a20aa71a7a9f36b4ae892918604bb7fddaff2cbf0a47d0f31a7938f8954b442","gradi'
    'ent_state":"active","gradient_dtype":"float64","gradient_scalar":0.05831282721642349,"gradient_sha25'
    '6":"9d8b9c3bfbc410de08e486ff5014525f1faa600b54766551d4bd7b46c6b7ff2b"},{"collision":"cumulant","key"'
    ':"omega_b","dtype":"int64","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba9'
    '95a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"not_applicable_integer","g'
    'radient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"cumulant","key":"om'
    'ega_b","dtype":"float16","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba995'
    'a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dtype":"fl'
    'oat16","gradient_scalar":-0.177490234375,"gradient_sha256":"3a0560f4c097fe976a520b973011acab59b28ff7'
    '557063373e58f6fd67c59e1d"},{"collision":"cumulant","key":"omega_b","dtype":"bfloat16","output_dtype"'
    ':"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec7'
    '64bec1331bcb2","gradient_state":"active","gradient_dtype":"bfloat16","gradient_scalar":-0.177734375,'
    '"gradient_sha256":"9ed05d7fe51599eda3290d5b96fc656fb8b180d5814c6f94884b4c56aef07e51"},{"collision":"'
    'cumulant","key":"omega_b","dtype":"float32","output_dtype":"float64","output_finite":true,"output_sh'
    'a256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","'
    'gradient_dtype":"float32","gradient_scalar":-0.17756962776184082,"gradient_sha256":"f62422906de91b87'
    'ceb02deac46c411bb536a135851f04dfd1a8440470616ea9"},{"collision":"cumulant","key":"omega_b","dtype":"'
    'float64","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59'
    '221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dtype":"float64","gradient'
    '_scalar":-0.1775696251322555,"gradient_sha256":"39fa048fb7457a561d2453f7bca17f35373313e0a28845872be2'
    '74c6304491b3"},{"collision":"cumulant","key":"omega_odd","dtype":"int64","output_dtype":"float64","o'
    'utput_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2'
    '","gradient_state":"not_applicable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_s'
    'ha256":null},{"collision":"cumulant","key":"omega_odd","dtype":"float16","output_dtype":"float64","o'
    'utput_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2'
    '","gradient_state":"inert_parameter","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":'
    'null},{"collision":"cumulant","key":"omega_odd","dtype":"bfloat16","output_dtype":"float64","output_'
    'finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gra'
    'dient_state":"inert_parameter","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},'
    '{"collision":"cumulant","key":"omega_odd","dtype":"float32","output_dtype":"float64","output_finite"'
    ':true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_s'
    'tate":"inert_parameter","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"colli'
    'sion":"cumulant","key":"omega_odd","dtype":"float64","output_dtype":"float64","output_finite":true,"'
    'output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"'
    'inert_parameter","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"'
    'cumulant","key":"omega_even","dtype":"int64","output_dtype":"float64","output_finite":true,"output_s'
    'ha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"not_appl'
    'icable_integer","gradient_dtype":null,"gradient_scalar":null,"gradient_sha256":null},{"collision":"c'
    'umulant","key":"omega_even","dtype":"float16","output_dtype":"float64","output_finite":true,"output_'
    'sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active"'
    ',"gradient_dtype":"float16","gradient_scalar":0.595703125,"gradient_sha256":"756abbe3af97e96c5692f39'
    'b3dffd9431c1a91f2f7ab772575340378855a9550"},{"collision":"cumulant","key":"omega_even","dtype":"bflo'
    'at16","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221'
    '140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dtype":"bfloat16","gradient_s'
    'calar":0.59765625,"gradient_sha256":"fcb88a86bd66b49043eaad66ee6faffa346808e00ffb7444b64b5cc7e6683ab'
    '2"},{"collision":"cumulant","key":"omega_even","dtype":"float32","output_dtype":"float64","output_fi'
    'nite":true,"output_sha256":"e6f81bbba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradi'
    'ent_state":"active","gradient_dtype":"float32","gradient_scalar":0.5958074331283569,"gradient_sha256'
    '":"a2a6ce6d874f0121859290c9dfddeeb3e6f9d1abe127f0086560d9311dc1d27c"},{"collision":"cumulant","key":'
    '"omega_even","dtype":"float64","output_dtype":"float64","output_finite":true,"output_sha256":"e6f81b'
    'bba995a449f22b93e8bd59221140da3b1bdd05c105ec764bec1331bcb2","gradient_state":"active","gradient_dtyp'
    'e":"float64","gradient_scalar":0.5958074551959438,"gradient_sha256":"37fe18bc00b8f4c1a801651aa822ee6'
    'a3102cbc51857875a13b37e26e4a94d3c"}],"gradient_fd":[{"collision":"mrt","key":"s_e","epsilon":1e-05,"'
    'gradient_ad":1.3234926880894686,"gradient_fd":1.3234926881080329,"relative_error":1.4026719910255236'
    'e-11,"nonzero":true,"pass":true},{"collision":"cumulant","key":"omega_b","epsilon":1e-05,"gradient_a'
    'd":-0.1775696251322555,"gradient_fd":-0.1775696251295472,"relative_error":1.525207816297612e-11,"non'
    'zero":true,"pass":true}],"summary":{"invalid_cases":21,"value_errors":21,"warning_count":0,"valid_ca'
    'ses":35,"valid_hash_mismatches":0,"mismatches":[],"gradient_fd_cases":2,"gradient_fd_max_relative":1'
    '.525207816297612e-11,"gradient_fd_pass":true,"pass":true}}'
)

BEFORE = json.loads(_BEFORE_JSON)
AFTER = json.loads(_AFTER_JSON)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "gemm_step.py"
COLLISIONS: dict[str, tuple[str, ...]] = {
    "mrt": ("s_e", "s_eps", "s_q", "s_pi"),
    "cumulant": ("omega_b", "omega_odd", "omega_even"),
}
INVALID_DTYPES = (torch.complex64, torch.complex128, torch.bool)
VALID_DTYPES = (torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64)
TAU = 0.8
SEED = 223569


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_sha256(value: torch.Tensor | None) -> str | None:
    if value is None:
        return None
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(SEED)
    f = torch.rand((19, 2, 3, 4), generator=generator, dtype=torch.float64)
    f = f / f.sum(dim=0, keepdim=True)
    probe = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    return f, probe


def _provenance(f: torch.Tensor, probe: torch.Tensor) -> dict[str, Any]:
    return {
        "task_key": TASK_KEY,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": "cpu",
        "source_sha256": _sha256_file(SOURCE),
        "script_sha256": _sha256_file(Path(__file__)),
        "state_sha256": _tensor_sha256(f),
        "probe_sha256": _tensor_sha256(probe),
        "seed": SEED,
        "shape": list(f.shape),
        "tau": TAU,
    }


def _invalid_value(dtype: torch.dtype) -> torch.Tensor:
    if dtype.is_complex:
        return torch.tensor(1.0 + 0.2j, dtype=dtype)
    return torch.tensor(True, dtype=dtype)


def _run_invalid(f: torch.Tensor) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for collision, keys in COLLISIONS.items():
        for key in keys:
            for dtype in INVALID_DTYPES:
                value = _invalid_value(dtype)
                row: dict[str, Any] = {
                    "collision": collision,
                    "key": key,
                    "dtype": str(dtype).split(".")[-1],
                }
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        out = differentiable_step_gemm(
                            f, tau=TAU, collision=collision, collision_rates={key: value}
                        )
                    except Exception as exc:  # evidence records the public failure mode
                        row["raised"] = type(exc).__name__
                        row["message"] = str(exc)[:240]
                        row["output_dtype"] = None
                        row["output_finite"] = None
                    else:
                        row["raised"] = None
                        row["message"] = None
                        row["output_dtype"] = str(out.dtype).split(".")[-1]
                        row["output_finite"] = bool(torch.isfinite(out).all())
                row["warning_count"] = len(caught)
                row["warning_categories"] = [w.category.__name__ for w in caught]
                rows.append(row)
    return rows


def _run_valid(f: torch.Tensor, probe: torch.Tensor) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for collision, keys in COLLISIONS.items():
        for key in keys:
            for dtype in VALID_DTYPES:
                value = torch.tensor(1, dtype=dtype, requires_grad=dtype.is_floating_point)
                out = differentiable_step_gemm(
                    f, tau=TAU, collision=collision, collision_rates={key: value}
                )
                grad = None
                gradient_state = "not_applicable_integer"
                if value.requires_grad:
                    if out.requires_grad:
                        (grad,) = torch.autograd.grad((out * probe).sum(), value, allow_unused=True)
                        gradient_state = "active" if grad is not None else "unused"
                    else:
                        gradient_state = "inert_parameter"
                rows.append(
                    {
                        "collision": collision,
                        "key": key,
                        "dtype": str(dtype).split(".")[-1],
                        "output_dtype": str(out.dtype).split(".")[-1],
                        "output_finite": bool(torch.isfinite(out).all()),
                        "output_sha256": _tensor_sha256(out),
                        "gradient_state": gradient_state,
                        "gradient_dtype": None if grad is None else str(grad.dtype).split(".")[-1],
                        "gradient_scalar": None if grad is None else float(grad.detach()),
                        "gradient_sha256": _tensor_sha256(grad),
                    }
                )
    return rows


def _run_gradient_fd(f: torch.Tensor, probe: torch.Tensor) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    eps = 1.0e-5
    for collision, key in (("mrt", "s_e"), ("cumulant", "omega_b")):
        value = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        out = differentiable_step_gemm(
            f, tau=TAU, collision=collision, collision_rates={key: value}
        )
        (grad,) = torch.autograd.grad((out * probe).sum(), value)
        plus = differentiable_step_gemm(
            f, tau=TAU, collision=collision, collision_rates={key: 1.0 + eps}
        )
        minus = differentiable_step_gemm(
            f, tau=TAU, collision=collision, collision_rates={key: 1.0 - eps}
        )
        fd = ((plus - minus) * probe).sum() / (2.0 * eps)
        ad_value = float(grad.detach())
        fd_value = float(fd.detach())
        relative = abs(ad_value - fd_value) / max(abs(fd_value), 1.0e-30)
        rows.append(
            {
                "collision": collision,
                "key": key,
                "epsilon": eps,
                "gradient_ad": ad_value,
                "gradient_fd": fd_value,
                "relative_error": relative,
                "nonzero": abs(ad_value) > 0.0,
                "pass": relative <= 1.0e-6,
            }
        )
    return rows


def _base_payload(f: torch.Tensor, probe: torch.Tensor) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "provenance": _provenance(f, probe),
        "thresholds": {
            "invalid_cases": 21,
            "valid_cases": 35,
            "after_warning_count": 0,
            "after_value_error_count": 21,
            "valid_hash_mismatches": 0,
            "gradient_fd_cases": 2,
            "gradient_fd_limit": 1.0e-6,
        },
    }


def run_before() -> dict[str, Any]:
    f, probe = _inputs()
    invalid = _run_invalid(f)
    valid = _run_valid(f, probe)
    accepted = [row for row in invalid if row["raised"] is None]
    runtime_errors = [row for row in invalid if row["raised"] == "RuntimeError"]
    mrt_complex64_warning = any(
        row["warning_count"] == 1
        for row in invalid
        if row["collision"] == "mrt" and row["key"] == "s_e" and row["dtype"] == "complex64"
    )
    mrt_complex128_silent = all(
        row["raised"] is None and row["warning_count"] == 0
        for row in invalid
        if row["collision"] == "mrt" and row["dtype"] == "complex128"
    )
    cumulant_complex_output = all(
        row["raised"] is None and row["output_dtype"] == "complex128"
        for row in invalid
        if row["collision"] == "cumulant"
        and row["key"] in ("omega_b", "omega_even")
        and row["dtype"].startswith("complex")
    )
    reproduced = (
        len(invalid) == 21
        and len(accepted) == 19
        and len(runtime_errors) == 2
        and mrt_complex64_warning
        and mrt_complex128_silent
        and cumulant_complex_output
        and len(valid) == 35
    )
    payload = _base_payload(f, probe)
    payload.update(
        {
            "phase": "before",
            "invalid": invalid,
            "valid": valid,
            "summary": {
                "invalid_cases": len(invalid),
                "accepted_invalid": len(accepted),
                "runtime_errors": len(runtime_errors),
                "mrt_complex64_warning": mrt_complex64_warning,
                "mrt_complex128_silent_accept": mrt_complex128_silent,
                "cumulant_complex_output": cumulant_complex_output,
                "valid_cases": len(valid),
                "reproduced": reproduced,
            },
        }
    )
    return payload


def run_after(before: dict[str, Any]) -> dict[str, Any]:
    f, probe = _inputs()
    invalid = _run_invalid(f)
    valid = _run_valid(f, probe)
    gradient_fd = _run_gradient_fd(f, probe)
    before_valid = {
        (row["collision"], row["key"], row["dtype"]): row for row in before["valid"]
    }
    mismatches = []
    for row in valid:
        key = (row["collision"], row["key"], row["dtype"])
        old = before_valid[key]
        if row["output_sha256"] != old["output_sha256"]:
            mismatches.append({"case": list(key), "field": "output_sha256"})
        if row["gradient_sha256"] != old["gradient_sha256"]:
            mismatches.append({"case": list(key), "field": "gradient_sha256"})
        if row["gradient_state"] != old["gradient_state"]:
            mismatches.append({"case": list(key), "field": "gradient_state"})
    value_errors = sum(row["raised"] == "ValueError" for row in invalid)
    warning_count = sum(row["warning_count"] for row in invalid)
    passed = (
        len(invalid) == 21
        and value_errors == 21
        and warning_count == 0
        and len(valid) == 35
        and not mismatches
        and all(row["output_finite"] for row in valid)
        and len(gradient_fd) == 2
        and all(row["pass"] for row in gradient_fd)
    )
    payload = _base_payload(f, probe)
    payload.update(
        {
            "phase": "after",
            "invalid": invalid,
            "valid": valid,
            "gradient_fd": gradient_fd,
            "summary": {
                "invalid_cases": len(invalid),
                "value_errors": value_errors,
                "warning_count": warning_count,
                "valid_cases": len(valid),
                "valid_hash_mismatches": len(mismatches),
                "mismatches": mismatches,
                "gradient_fd_cases": len(gradient_fd),
                "gradient_fd_max_relative": max(row["relative_error"] for row in gradient_fd),
                "gradient_fd_pass": all(row["pass"] for row in gradient_fd),
                "pass": passed,
            },
        }
    )
    return payload


def verify_before(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if payload.get("schema") != SCHEMA or payload.get("task_key") != TASK_KEY:
        problems.append("unexpected schema or task key")
    if payload.get("phase") != "before":
        problems.append("before payload has wrong phase")
    summary = payload.get("summary", {})
    expected = {
        "invalid_cases": 21,
        "accepted_invalid": 19,
        "runtime_errors": 2,
        "mrt_complex64_warning": True,
        "mrt_complex128_silent_accept": True,
        "cumulant_complex_output": True,
        "valid_cases": 35,
        "reproduced": True,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            problems.append(f"before summary {key} mismatch")
    if len(payload.get("invalid", [])) != 21 or len(payload.get("valid", [])) != 35:
        problems.append("before row coverage mismatch")
    return problems


def verify_after(payload: dict[str, Any], before: dict[str, Any]) -> list[str]:
    problems = verify_before(before)
    if payload.get("schema") != SCHEMA or payload.get("task_key") != TASK_KEY:
        problems.append("unexpected schema or task key")
    if payload.get("phase") != "after":
        problems.append("after payload has wrong phase")
    summary = payload.get("summary", {})
    expected = {
        "invalid_cases": 21,
        "value_errors": 21,
        "warning_count": 0,
        "valid_cases": 35,
        "valid_hash_mismatches": 0,
        "gradient_fd_cases": 2,
        "gradient_fd_pass": True,
        "pass": True,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            problems.append(f"after summary {key} mismatch")
    if len(payload.get("invalid", [])) != 21 or len(payload.get("valid", [])) != 35:
        problems.append("after row coverage mismatch")
    if any(row.get("raised") != "ValueError" for row in payload.get("invalid", [])):
        problems.append("after invalid input was not rejected with ValueError")
    if any(row.get("warning_count") != 0 for row in payload.get("invalid", [])):
        problems.append("after invalid input emitted a warning")
    gradient_fd = payload.get("gradient_fd", [])
    if len(gradient_fd) != 2 or any(not row.get("pass") for row in gradient_fd):
        problems.append("after gradient finite-difference gate failed")
    before_valid = {
        (row["collision"], row["key"], row["dtype"]): row for row in before.get("valid", [])
    }
    for row in payload.get("valid", []):
        old = before_valid.get((row["collision"], row["key"], row["dtype"]))
        if old is None:
            problems.append("after valid case missing from before baseline")
            continue
        if row["output_sha256"] != old["output_sha256"]:
            problems.append("after valid forward hash changed")
        if row["gradient_sha256"] != old["gradient_sha256"]:
            problems.append("after valid gradient hash changed")
    return problems


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_or_embedded(path: Path, embedded: dict[str, Any]) -> dict[str, Any]:
    return _load(path) if path.exists() else embedded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after", "check"), required=True)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_dir = ROOT / "docs" / "theme-adapp-1229-2235-69"
    if args.phase == "before":
        payload = run_before()
        problems = verify_before(payload)
        output = args.output or default_dir / "before.json"
        _write(output, payload)
        result = {"phase": "before", "output": str(output), "problems": problems}
        print(json.dumps(result, ensure_ascii=False))
        return 0 if not problems else 1
    if args.phase == "after":
        before_path = args.before or default_dir / "before.json"
        before = _load_or_embedded(before_path, BEFORE)
        payload = run_after(before)
        problems = verify_after(payload, before)
        output = args.output or default_dir / "after.json"
        _write(output, payload)
        result = {"phase": "after", "output": str(output), "problems": problems}
        print(json.dumps(result, ensure_ascii=False))
        return 0 if not problems else 1
    before_path = args.before or default_dir / "before.json"
    after_path = args.output or default_dir / "after.json"
    before = _load_or_embedded(before_path, BEFORE)
    after = _load_or_embedded(after_path, AFTER)
    problems = verify_after(after, before)
    result = {
        "phase": "check",
        "before": str(before_path),
        "after": str(after_path),
        "summary": after.get("summary"),
        "problems": problems,
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
