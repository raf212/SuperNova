// Copyright (c) 2025 Rifatul Majumder and contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once 
#include <SuperNova>

#include <boost/test/unit_test.hpp>

using BidirectionalInMemGraph::FabricExecutionGate;

BOOST_AUTO_TEST_SUITE(fabric_execution)

BOOST_AUTO_TEST_CASE(readleas_block_an_exclucive_epoch_until_release)
{
    FabricExecutionGate gate;
    auto first = gate.TryRead();
    auto second = gate.TryRead();
    BOOST_REQUIRE(static_cast<bool>(first));
    BOOST_REQUIRE(static_cast<bool>(second));
    BOOST_TEST(!gate.TryEpoch());

    first.Reset();
    BOOST_TEST(!gate.TryEpoch());
    second.Reset();

    auto epoch = gate.TryEpoch();
    BOOST_REQUIRE(epoch.Owns(gate));
    BOOST_TEST(!gate.TryRead());
    BOOST_TEST(!gate.TryMaintenance());
    BOOST_TEST(static_cast<bool>(gate.TryRead(true)));

    epoch.Reset();
    BOOST_TEST(static_cast<bool>(gate.TryRead()));
}

BOOST_AUTO_TEST_CASE(poisoned_gate_requires_maintanance_to_resume)
{
    FabricExecutionGate gate;
    gate.Poison();

    BOOST_TEST(!gate.TryRead());
    BOOST_TEST(!gate.TryEpoch());
    BOOST_TEST(!gate.ConfirmedRestored());

    auto maintenance = gate.TryMaintenance();
    BOOST_REQUIRE(maintenance.Owns(gate));
    BOOST_REQUIRE(gate.ConfirmedRestored());
    maintenance.Reset();

    BOOST_TEST(!gate.IsPoisoned());
    BOOST_TEST(static_cast<bool>(gate.TryEpoch()));
}

BOOST_AUTO_TEST_CASE(exclucive_epoch_blocks_others_threads_with_pin_permission)
{
    FabricExecutionGate gate;
    auto epoch = gate.TryEpoch();
    BOOST_REQUIRE(epoch.Owns(gate));

    bool read_admitted = true;
    bool epoch_admitted = true;
    std::thread contender([&]
    {
        read_admitted = static_cast<bool>(gate.TryRead(true));
        epoch_admitted = static_cast<bool>(gate.TryEpoch());
    });
    contender.join();

    BOOST_TEST(!read_admitted);
    BOOST_TEST(!epoch_admitted);
}

BOOST_AUTO_TEST_SUITE_END()
