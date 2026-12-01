# The snapshot's Windows bootstrap needed this dependency with static LLVM.
# Add it without editing the checked-out AdaptiveCpp sources.
function(supernova_link_llvm_passes)
    if(TARGET AdaptiveCpp AND TARGET LLVMPasses)
        cmake_policy(SET CMP0079 NEW)
        target_link_libraries(AdaptiveCpp PUBLIC LLVMPasses)
    endif()
endfunction()

if(WIN32 AND LLVM_ADAPTIVECPP_LINK_INTO_TOOLS)
    cmake_language(DEFER CALL supernova_link_llvm_passes)
endif()
