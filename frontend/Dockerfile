FROM node:22-alpine

WORKDIR /app

COPY package.json ./
RUN npm install

COPY . .

RUN npm run build

# Copy static assets to standalone directory so server.js can serve CSS and JS chunks
RUN cp -r .next/static .next/standalone/.next/static

CMD ["npm", "run", "start"]
