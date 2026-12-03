#!/bin/bash
curl -s -X POST http://127.0.0.1:8010/tensor/login -d "username=eco_admin&password=eco_admin" > /tmp/token.json
cat /tmp/token.json