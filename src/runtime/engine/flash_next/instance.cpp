#include "runtime/engine/flash_next/instance.h"

#include "ninfer/types.h"

namespace ninfer::flashnext_runtime {

// The constructor is the same for every contract of the family; the template member is defined
// here so the emission stays out of the headers.
template <class Package>
FlashNextInstanceT<Package>::FlashNextInstanceT(
    std::unique_ptr<typename ModelContract::LoadedModel> source, const EngineOptions& options)
    : model(std::move(source)), frontend(ModelContract::make_frontend(*model, options)),
      capacity(options.max_context) {}

// The registered contracts.
template struct FlashNextInstanceT<models::qwen3_8_flash_next_125b_a6b::Package>;
template struct FlashNextInstanceT<models::qwen4_35b_a3b::Package>;

} // namespace ninfer::flashnext_runtime
