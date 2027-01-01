/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef MEMORYBATTER_H
#define MEMORYBATTER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* All returned strings are UTF-8 JSON. Release each one exactly once with mb_free.
   mb_open accepts {"dimension":512,"path":"db"} or omit path for an in-memory DB.
   mb_execute accepts the CLI protocol. Use NULL,0 for a JSON-only request.
   A search can pass a single aligned float vector instead of JSON "vector".
   For apply and search_many, set top-level "vector_rows":[0,2,...] to strictly
   increasing zero-based indices of upserts or queries. Pass one contiguous
   row-major float matrix in this order. len counts floats, not bytes.
   Keep both buffers alive until the call returns. Maximum matrix size 128 MiB. */
char *mb_open(const char *options);
char *mb_execute(uint64_t handle, const char *request, const float *vector, size_t len);
void mb_close(uint64_t handle);
void mb_free(char *response);
#ifdef __cplusplus
}
#endif
#endif
