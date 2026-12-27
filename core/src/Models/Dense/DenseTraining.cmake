# Optional native training target, separate from the ordinary core library.

if(SUPERNOVA_ENABLE_DENSE_TRAINING)
    if(NOT DENSE_TRAINING_SOURCES)
        message(FATAL_ERROR
            "SUPERNOVA_ENABLE_DENSE_TRAINING=ON requires the native training sources "
            "under core/src/Models/Dense. "
            "Integrate the Dense training sources or configure with the option OFF."
        )
    endif()
    list(FILTER DENSE_TRAINING_SOURCES EXCLUDE REGEX "/src/Execution/Providers[.]cpp$")
    add_library(supernova_dense_training STATIC ${DENSE_TRAINING_SOURCES})
    add_library(SuperNova::DenseTraining ALIAS supernova_dense_training)
    set_property(TARGET supernova_dense_training PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(supernova_dense_training PUBLIC SN_ENABLE_DENSE_TRAINING=1)
    if(SUPERNOVA_BUILD_PYTHON)
        target_link_libraries(supernova_dense_training PUBLIC supernova_core_pic)
    else()
        target_link_libraries(supernova_dense_training PUBLIC supernova_core)
    endif()
    supernova_enable_adaptivecpp(supernova_dense_training PUBLIC ${DENSE_TRAINING_SOURCES})
    supernova_optimize_compile(supernova_dense_training)
endif()
